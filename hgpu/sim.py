"""highway-v0 dynamics for a batch of roads, in PyTorch.

One tensor row per road, one column per vehicle; column 0 is the ego vehicle (an MDPVehicle), the others are
IDMVehicles. Every rule of highway-env 1.12.2 used by highway-v0 is written here with the same floating-point
operations in the same order, so that with `exact=True` every state equals highway-env's bit for bit:

* sine, cosine, tangent, arctangent, arcsine, power and square root go through numpy, as in highway-env
  (`MathOps`; torch's CPU square root is not correctly rounded), and so do the dot products, norms and polygon
  rotations highway-env computes with numpy's BLAS-backed matmul (`MathOps.dot2`, `norm2`, `corners`);
* every other operation is a single IEEE operation (+, -, *, /, comparisons), which torch computes exactly like
  numpy. No fused operation (addcmul, lerp, ...) is used, and divisions go through `_div`.

With `exact=False` these `MathOps` operations run on the device with torch, which is faster on a GPU but may differ
from numpy in the last bit, so trajectories may drift apart from highway-v0 over an episode.

The rules mirrored, by highway-env source:
* `AbstractEnv._simulate`: `simulation_frequency // policy_frequency` frames per step (15 by default); the ego's
  high-level action at the first frame; then `Road.act` and `Road.step(1 / simulation_frequency)`.
* `MDPVehicle.act`, `ControlledVehicle.act/steering_control/speed_control` for the ego.
* `IDMVehicle.act/change_lane_policy/mobil/acceleration/desired_gap/step` for the others. `Road.act` runs the
  vehicles one after the other, and the abort rule of `change_lane_policy` reads the target lanes of the vehicles
  that already acted: `_lane_targets` reproduces that order exactly (see there).
* `Vehicle.step/clip_actions/on_state_update`, `RoadNetwork.get_closest_lane_index`.
* `Road.neighbour_vehicles`, `RoadObject.handle_collisions/_is_colliding`, `utils.are_polygons_intersecting`.
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass

import numpy as np
import torch

from hgpu.scene import Scene

F64 = torch.float64
LENGTH, WIDTH = 5.0, 2.0                      # Vehicle.LENGTH, Vehicle.WIDTH
DIAGONAL = math.sqrt(LENGTH ** 2 + WIDTH ** 2)
LANE_WIDTH, LANE_LENGTH, VEHICLE_LENGTH = 4.0, 10000.0, 5.0   # StraightLane defaults, AbstractLane.VEHICLE_LENGTH
SPEED_LIMIT = 30.0
MAX_SPEED, MIN_SPEED = 40.0, -40.0
KP_A, KP_HEADING, KP_LATERAL = 1 / 0.6, 1 / 0.2, 1 / 0.6      # ControlledVehicle: 1 / TAU_*
MAX_STEERING = math.pi / 3
TARGET_SPEEDS = (20.0, 25.0, 30.0)            # MDPVehicle.DEFAULT_TARGET_SPEEDS
ACC_MAX, COMFORT_ACC_MAX, COMFORT_ACC_MIN = 6.0, 3.0, -5.0
DISTANCE_WANTED, TIME_WANTED = 5.0 + LENGTH, 1.5
GAP_DIVISOR = 2 * math.sqrt(-COMFORT_ACC_MAX * COMFORT_ACC_MIN)
MIN_ACC_GAIN, MAX_BRAKING_IMPOSED, LANE_CHANGE_DELAY = 0.2, 2.0, 1.0
CORNERS = ((-LENGTH / 2, -WIDTH / 2), (-LENGTH / 2, WIDTH / 2), (LENGTH / 2, WIDTH / 2), (LENGTH / 2, -WIDTH / 2))
LANE_LEFT, IDLE, LANE_RIGHT, FASTER, SLOWER = range(5)


class MathOps:
    """The transcendental functions: numpy's (exact) or torch's (fast)."""

    def __init__(self, exact: bool):
        self.exact = exact

    @staticmethod
    def _numpy(fn, *ts: torch.Tensor) -> torch.Tensor:
        out = fn(*(t.detach().cpu().numpy() for t in ts))
        return torch.from_numpy(np.asarray(out, dtype=np.float64)).to(ts[0].device)

    def sin(self, t):
        return self._numpy(np.sin, t) if self.exact else torch.sin(t)

    def cos(self, t):
        return self._numpy(np.cos, t) if self.exact else torch.cos(t)

    def tan(self, t):
        return self._numpy(np.tan, t) if self.exact else torch.tan(t)

    def arctan(self, t):
        return self._numpy(np.arctan, t) if self.exact else torch.atan(t)

    def arcsin(self, t):
        return self._numpy(np.arcsin, t) if self.exact else torch.asin(t)

    def power(self, a, b):
        return self._numpy(np.power, a, b) if self.exact else torch.pow(a, b)

    # highway-env's 2-vector dot products, norms and polygon rotations go through BLAS, which may fuse
    # multiply-adds on some CPUs: exact mode makes the same numpy calls, batched.
    def dot2(self, ax, ay, bx, by):
        """`np.dot` of the 2-vectors (ax, ay) and (bx, by), element-wise (broadcast)."""
        if not self.exact:
            return ax * bx + ay * by
        ax, ay, bx, by = torch.broadcast_tensors(ax, ay, bx, by)
        n = lambda t: t.detach().cpu().numpy()  # noqa: E731
        a = np.stack([n(ax), n(ay)], -1).reshape(-1, 1, 2)
        b = np.stack([n(bx), n(by)], -1).reshape(-1, 2, 1)
        # numpy computes each (1x2) @ (2x1) item with DOUBLE_dot, the function behind `a.dot(b)`
        return torch.from_numpy(np.matmul(a, b).reshape(ax.shape)).to(ax.device)

    def norm2(self, x, y):
        """`np.linalg.norm` of the 2-vectors (x, y): sqrt(v.dot(v))."""
        if not self.exact:
            return torch.sqrt(x * x + y * y)
        return self._numpy(np.sqrt, self.dot2(x, y, x, y))

    def corners(self, cos_h, sin_h, px, py):
        """The four corners of `RoadObject.polygon` (rotation @ points, plus the position): xs, ys [..., 4]."""
        if not self.exact:
            xs = torch.stack([cos_h * cx + -sin_h * cy + px for cx, cy in CORNERS], -1)
            ys = torch.stack([sin_h * cx + cos_h * cy + py for cx, cy in CORNERS], -1)
            return xs, ys
        c, s = cos_h.detach().cpu().numpy(), sin_h.detach().cpu().numpy()
        rotation = np.empty(c.shape + (2, 2))
        rotation[..., 0, 0], rotation[..., 0, 1], rotation[..., 1, 0], rotation[..., 1, 1] = c, -s, s, c
        points = np.array(CORNERS).T   # built as polygon() builds it: a transposed 4x2 array
        rotated = torch.from_numpy(np.matmul(rotation, points)).to(px.device)
        return rotated[..., 0, :] + px[..., None], rotated[..., 1, :] + py[..., None]


@dataclass
class State:
    """Every dynamic field of the vehicles of B roads; [B, N] tensors, `speed_index` is [B] (the ego's)."""
    present: torch.Tensor
    x: torch.Tensor
    y: torch.Tensor
    heading: torch.Tensor
    speed: torch.Tensor
    lane: torch.Tensor
    target_lane: torch.Tensor
    target_speed: torch.Tensor
    delta: torch.Tensor
    timer: torch.Tensor
    crashed: torch.Tensor
    has_impact: torch.Tensor
    impact_x: torch.Tensor
    impact_y: torch.Tensor
    steering: torch.Tensor
    acceleration: torch.Tensor
    speed_index: torch.Tensor

    @property
    def batch(self) -> int:
        return self.x.shape[0]


def _clip(t, lo, hi):
    return torch.clamp(t, lo, hi)


def _not_zero(t, eps=1e-2):
    """`utils.not_zero`. eps as a tensor of t's dtype: torch.where of two Python floats would round it to float32."""
    e = torch.full_like(t, eps)
    return torch.where(t.abs() > eps, t, torch.where(t >= 0, e, -e))


def _div(a, b):
    """a / b as one IEEE division. torch computes `number / tensor`, and on CUDA `tensor / number`, as a
    multiplication by a rounded reciprocal, which can differ from numpy in the last bit."""
    like = b if torch.is_tensor(b) else a
    return torch.div(torch.as_tensor(a, dtype=F64, device=like.device), torch.as_tensor(b, dtype=F64, device=like.device))


COMPENSATED_SUM = sys.version_info >= (3, 12)   # CPython 3.12 made sum() of floats compensated (gh-100425)


def py_sum(items):
    """`sum(items)` of Python floats, element-wise, as this interpreter adds them: left to right before
    CPython 3.12, with Neumaier compensation since."""
    f = 0.0 + items[0]
    if not COMPENSATED_SUM:
        for x in items[1:]:
            f = f + x
        return f
    c = torch.zeros_like(f)
    for x in items[1:]:
        t = f + x
        c = c + torch.where(f.abs() >= x.abs(), (f - t) + x, (x - t) + f)
        f = t
    return torch.where((c != 0) & torch.isfinite(c), f + c, f)


def _py_max(a, b):
    """Python's `max(a, b)`: b only if b > a."""
    return torch.where(b > a, b, a)


def _py_min(a, b):
    """Python's `min(a, b)`: b only if b < a."""
    return torch.where(b < a, b, a)


def _gather(t, idx):
    """t[b, idx[b, i]] with idx = -1 read as column 0 (callers mask those)."""
    return torch.gather(t, 1, idx.clamp(min=0))


class Simulator:
    def __init__(self, n_max: int, lanes: int = 4, device: str | torch.device = "cpu", exact: bool = True,
                 simulation_frequency: int = 15, policy_frequency: int = 1):
        self.n, self.lanes, self.device = int(n_max), int(lanes), torch.device(device)
        self.m = MathOps(exact)
        self.frames = int(simulation_frequency // policy_frequency)
        # highway-env divides by the frequency only inside its frame loop: no frame (frequency 0) is no division
        self.dt = 1 / simulation_frequency if self.frames > 0 else None
        self.lane_y = torch.arange(self.lanes, device=self.device, dtype=F64) * LANE_WIDTH
        self.target_speeds = torch.tensor(TARGET_SPEEDS, dtype=F64, device=self.device)
        self.col = torch.arange(self.n, device=self.device)

    # ----------------------------------------------------------------------------------------------- state
    def empty(self, batch: int) -> State:
        z = lambda dtype=F64: torch.zeros(batch, self.n, dtype=dtype, device=self.device)  # noqa: E731
        return State(present=z(torch.bool), x=z(), y=z(), heading=z(), speed=z(), lane=z(torch.int64),
                     target_lane=z(torch.int64), target_speed=z(), delta=z(), timer=z(), crashed=z(torch.bool),
                     has_impact=z(torch.bool), impact_x=z(), impact_y=z(), steering=z(), acceleration=z(),
                     speed_index=torch.zeros(batch, dtype=torch.int64, device=self.device))

    def load(self, scenes: list[Scene]) -> State:
        state = self.empty(len(scenes))
        self.reset_rows(state, list(range(len(scenes))), scenes)
        return state

    def reset_rows(self, state: State, rows: list[int], scenes: list[Scene]) -> None:
        """Put new initial scenes in some rows (the other rows are untouched)."""
        for b, sc in zip(rows, scenes):
            if sc.n > self.n:
                raise ValueError(f"scene has {sc.n} vehicles, the simulator holds {self.n}")
            k = sc.n
            for name in ("x", "y", "heading", "speed", "target_speed"):
                getattr(state, name)[b] = 0.0
                getattr(state, name)[b, :k] = torch.from_numpy(getattr(sc, name)).to(self.device)
            delta, timer = sc.delta.copy(), sc.timer.copy()
            delta[0], timer[0] = 4.0, 0.0                    # the ego has neither; any finite value
            state.delta[b], state.timer[b] = 4.0, 0.0
            state.delta[b, :k] = torch.from_numpy(delta).to(self.device)
            state.timer[b, :k] = torch.from_numpy(timer).to(self.device)
            state.lane[b], state.target_lane[b] = 0, 0
            state.lane[b, :k] = torch.from_numpy(sc.lane).to(self.device)
            state.target_lane[b, :k] = torch.from_numpy(sc.target_lane).to(self.device)
            state.present[b] = self.col < k
            for name in ("crashed", "has_impact"):
                getattr(state, name)[b] = False
            for name in ("impact_x", "impact_y", "steering", "acceleration"):
                getattr(state, name)[b] = 0.0
            state.speed_index[b] = sc.speed_index

    def read(self, state: State, b: int) -> dict[str, np.ndarray]:
        """One road's fields as numpy arrays, in the layout of `tests.helpers.road_state`."""
        k = int(state.present[b].sum())
        f = lambda t: t[b, :k].detach().cpu().numpy().astype(np.float64)  # noqa: E731
        timer = f(state.timer)
        timer[0] = np.nan
        has = state.has_impact[b, :k].cpu().numpy()
        return {"x": f(state.x), "y": f(state.y), "heading": f(state.heading), "speed": f(state.speed),
                "lane": f(state.lane), "target_lane": f(state.target_lane), "target_speed": f(state.target_speed),
                "timer": timer, "crashed": f(state.crashed),
                "impact_x": np.where(has, f(state.impact_x), np.nan),
                "impact_y": np.where(has, f(state.impact_y), np.nan),
                "steering": f(state.steering), "acceleration": f(state.acceleration),
                "speed_index": np.array([float(state.speed_index[b])])}

    # ------------------------------------------------------------------------------------------------ step
    def step(self, state: State, action: torch.Tensor) -> None:
        """One policy step (`AbstractEnv._simulate`): the ego's action, then the frames."""
        for frame in range(self.frames):
            if frame == 0:
                self._ego_action(state, action.to(self.device))
            self._act(state)
            self._move(state)
            self._collide(state)

    # --------------------------------------------------------------------------------------------- helpers
    def _wrap_to_pi(self, t):
        return torch.remainder(t + math.pi, 2 * math.pi) - math.pi

    def _reachable(self, lane, x, y):
        """`AbstractLane.is_reachable_from` on a straight lane."""
        lateral = y - self.lane_y[lane.clamp(0, self.lanes - 1)]
        return (lateral.abs() <= 2 * LANE_WIDTH) & (0 <= x) & (x < LANE_LENGTH + VEHICLE_LENGTH)

    def _speed_to_index(self, speed):
        x = _div(speed - TARGET_SPEEDS[0], TARGET_SPEEDS[-1] - TARGET_SPEEDS[0])
        return _clip(torch.round(x * (len(TARGET_SPEEDS) - 1)), 0, len(TARGET_SPEEDS) - 1).to(torch.int64)

    def _neighbours(self, s: State, lane: torch.Tensor, who: torch.Tensor | None = None):
        """`Road.neighbour_vehicles(vehicle, lane)` for vehicles `who` ([B, Q] columns, default all) on lanes
        `lane` ([B, Q]): (front, rear) column indices, -1 if none.

        Front: the smallest x at or ahead, the last vehicle in list order among equals; rear: the largest x
        behind, the first among equals. Candidates are within 3 m of the lane centre (half width + margin 1).
        """
        if who is None:
            who = self.col.expand_as(s.x)
        valid_lane = (lane >= 0) & (lane < self.lanes)
        lane_y = self.lane_y[lane.clamp(0, self.lanes - 1)]
        xv, xi = s.x[:, None, :], torch.gather(s.x, 1, who)[:, :, None]
        on = (((s.y[:, None, :] - lane_y[:, :, None]).abs() <= LANE_WIDTH / 2 + 1)
              & (-VEHICLE_LENGTH <= xv) & (xv < LANE_LENGTH + VEHICLE_LENGTH)
              & s.present[:, None, :] & (who[:, :, None] != self.col) & valid_lane[:, :, None])
        ahead, behind = on & (xi <= xv), on & (xv < xi)
        inf = torch.tensor(math.inf, dtype=F64, device=self.device)
        front_x = torch.where(ahead, xv, inf).amin(-1, keepdim=True)
        front = torch.where(ahead & (xv == front_x), self.col, -1).amax(-1)
        rear_x = torch.where(behind, xv, -inf).amax(-1, keepdim=True)
        rear = torch.where(behind & (xv == rear_x), self.col, self.n).amin(-1)
        return front, torch.where(rear == self.n, -1, rear)

    def _desired_gap(self, s: State, kin, e, f):
        """`IDMVehicle.desired_gap(e, f)` (projected), e and f index tensors of the same shape."""
        cos_h, sin_h, vx, vy = kin
        dv = self.m.dot2(_gather(vx, e) - _gather(vx, f), _gather(vy, e) - _gather(vy, f), _gather(cos_h, e),
                         _gather(sin_h, e))
        ve = _gather(s.speed, e)
        return DISTANCE_WANTED + ve * TIME_WANTED + _div(ve * dv, GAP_DIVISOR)

    def _free_term(self, s: State, e, delta):
        """The free-road part of `IDMVehicle.acceleration(ego_vehicle=e)` with the exponent of the caller."""
        ve, ts = _gather(s.speed, e), _gather(s.target_speed, e)
        base = _div(torch.where(0 > ve, 0.0, ve), _not_zero(_clip(ts, 0, SPEED_LIMIT)).abs())
        return COMFORT_ACC_MAX * (1 - self.m.power(base, delta))

    def _acceleration(self, s: State, kin, free, e, f):
        """`IDMVehicle.acceleration(ego_vehicle=e, front_vehicle=f)` given its free-road part; 0 when e is None."""
        d = _gather(s.x, f) - _gather(s.x, e)
        q = _div(self._desired_gap(s, kin, e, f), _not_zero(d))
        acc = torch.where(f >= 0, free - COMFORT_ACC_MAX * (q * q), free)
        return torch.where(e >= 0, acc, 0.0)

    def _steering(self, target, y, heading, speed):
        """`ControlledVehicle.steering_control` on a straight lane (heading 0 everywhere)."""
        lateral = y - self.lane_y[target]
        lateral_speed_command = -KP_LATERAL * lateral
        nz = _not_zero(speed)
        heading_command = self.m.arcsin(_clip(_div(lateral_speed_command, nz), -1, 1))
        heading_ref = 0.0 + _clip(heading_command, -math.pi / 4, math.pi / 4)
        heading_rate_command = KP_HEADING * self._wrap_to_pi(heading_ref - heading)
        slip = self.m.arcsin(_clip(_div(LENGTH / 2, nz) * heading_rate_command, -1, 1))
        steering = self.m.arctan(2 * self.m.tan(slip))
        return _clip(steering, -MAX_STEERING, MAX_STEERING)

    # --------------------------------------------------------------------------------------- frame parts
    def _ego_action(self, s: State, action) -> None:
        """`DiscreteMetaAction.act` -> `MDPVehicle.act` with a high-level action."""
        faster, slower = action == FASTER, action == SLOWER
        index = self._speed_to_index(s.speed[:, 0]) + torch.where(faster, 1, -1)
        speed_change = faster | slower
        s.speed_index = torch.where(speed_change, _clip(index, 0, len(TARGET_SPEEDS) - 1), s.speed_index)
        s.target_speed[:, 0] = torch.where(speed_change, self.target_speeds[s.speed_index], s.target_speed[:, 0])
        target = s.target_lane[:, 0]
        candidate = _clip(target + torch.where(action == LANE_LEFT, -1, 1), 0, self.lanes - 1)
        lane_change = ((action == LANE_LEFT) | (action == LANE_RIGHT)) & self._reachable(candidate, s.x[:, 0], s.y[:, 0])
        s.target_lane[:, 0] = torch.where(lane_change, candidate, target)

    def _lane_targets(self, s: State, kin, front):
        """`IDMVehicle.change_lane_policy` of every IDM vehicle, as `Road.act` runs them one after the other.

        A vehicle that is changing lane aborts if another vehicle, not in its target lane but aiming at it, is
        ahead within the desired gap. "Aiming at it" reads the target lane of vehicles earlier in the list as
        already updated in this frame and of later vehicles as before the frame. The updates are found by
        iterating `T[j] = f_j(T[:j] new, T[j+1:] old)` until nothing changes: the fixed point of this triangular
        system is the sequential result. Lane choices of vehicles whose timer expired (MOBIL) read no target
        lane, so they are computed once.
        """
        idm = s.present & ~s.crashed & (self.col > 0)
        old = s.target_lane
        changing = idm & (s.lane != old)
        deciding = idm & (s.lane == old) & (LANE_CHANGE_DELAY < s.timer)
        s.timer = torch.where(deciding, 0.0, s.timer)

        decided = old.clone()
        free_self = self._free_term(s, self.col.expand_as(s.x), s.delta)
        self_a = self._acceleration(s, kin, free_self, self.col.expand_as(s.x), front)
        for side in (-1, 1):
            lane = s.lane + side
            ok = deciding & (lane >= 0) & (lane < self.lanes) & self._reachable(lane, s.x, s.y) & ~(s.speed.abs() < 1)
            new_front, new_rear = self._neighbours(s, lane)
            me = self.col.expand_as(s.x)
            new_following_pred_a = self._acceleration(s, kin, self._free_term(s, new_rear, s.delta), new_rear, me)
            ok = ok & ~(new_following_pred_a < -MAX_BRAKING_IMPOSED)
            self_pred_a = self._acceleration(s, kin, free_self, me, new_front)
            ok = ok & ~(self_pred_a - self_a < MIN_ACC_GAIN)
            decided = torch.where(ok, lane, decided)

        # Pairwise part of the abort rule, independent of the order: v is ahead of j within j's desired gap.
        j_idx = self.col[None, :, None].expand(s.batch, self.n, self.n)
        v_idx = self.col[None, None, :].expand(s.batch, self.n, self.n)
        d = s.x[:, None, :] - s.x[:, :, None]
        gap = self._desired_gap(s, kin, j_idx.reshape(s.batch, -1), v_idx.reshape(s.batch, -1)).reshape(d.shape)
        blocking = changing[:, :, None] & s.present[:, None, :] & (j_idx != v_idx) \
            & (s.lane[:, None, :] != old[:, :, None]) & (0 < d) & (d < gap)
        earlier = v_idx < j_idx
        targets = old
        for _ in range(self.n + 1):
            view = torch.where(earlier, targets[:, None, :], old[:, None, :])
            abort = (blocking & (view == old[:, :, None])).any(-1)
            new = torch.where(changing, torch.where(abort, s.lane, old), torch.where(deciding, decided, old))
            if torch.equal(new, targets):
                break
            targets = new
        else:
            raise RuntimeError("lane-change targets did not settle")
        return targets, free_self

    def _act(self, s: State) -> None:
        """`Road.act`: the ego's low-level control and every IDM vehicle's lane choice, steering, acceleration."""
        cos_h, sin_h = self.m.cos(s.heading), self.m.sin(s.heading)
        kin = (cos_h, sin_h, s.speed * cos_h, s.speed * sin_h)
        front, _ = self._neighbours(s, s.lane)
        targets, free_self = self._lane_targets(s, kin, front)
        idm = s.present & ~s.crashed & (self.col > 0)
        s.target_lane = torch.where(idm, targets, s.target_lane)

        steering = self._steering(s.target_lane, s.y, s.heading, s.speed)
        me = self.col.expand_as(s.x)
        acc = self._acceleration(s, kin, free_self, me, front)
        target_front, _ = self._neighbours(s, s.target_lane)
        acc_target = self._acceleration(s, kin, free_self, me, target_front)
        acc = torch.where(s.lane != s.target_lane, _py_min(acc, acc_target), acc)
        acc = _clip(acc, -ACC_MAX, ACC_MAX)

        ego_acc = KP_A * (s.target_speed[:, 0] - s.speed[:, 0])
        s.steering = torch.where(idm, steering, s.steering)
        s.acceleration = torch.where(idm, acc, s.acceleration)
        s.steering[:, 0] = torch.where(s.present[:, 0], steering[:, 0], s.steering[:, 0])
        s.acceleration[:, 0] = torch.where(s.present[:, 0], ego_acc, s.acceleration[:, 0])

    def _move(self, s: State) -> None:
        """`Road.step`, first part: every vehicle's `step(dt)` (timer, clip_actions, bicycle model, lane)."""
        p, dt = s.present, self.dt
        s.timer = torch.where(p & (self.col > 0), s.timer + dt, s.timer)
        steering = torch.where(s.crashed, 0.0, s.steering)
        acc = torch.where(s.crashed, -1.0 * s.speed, s.acceleration)
        acc = torch.where(s.speed > MAX_SPEED, _py_min(acc, 1.0 * (MAX_SPEED - s.speed)),
                          torch.where(s.speed < MIN_SPEED, _py_max(acc, 1.0 * (MIN_SPEED - s.speed)), acc))
        s.steering = torch.where(p, steering, s.steering)
        s.acceleration = torch.where(p, acc, s.acceleration)

        beta = self.m.arctan(1 / 2 * self.m.tan(steering))
        x = s.x + s.speed * self.m.cos(s.heading + beta) * dt
        y = s.y + s.speed * self.m.sin(s.heading + beta) * dt
        hit = p & s.has_impact
        x = torch.where(hit, x + s.impact_x, x)
        y = torch.where(hit, y + s.impact_y, y)
        heading = s.heading + _div(s.speed * self.m.sin(beta), LENGTH / 2) * dt
        speed = s.speed + acc * dt
        s.x, s.y = torch.where(p, x, s.x), torch.where(p, y, s.y)
        s.heading, s.speed = torch.where(p, heading, s.heading), torch.where(p, speed, s.speed)
        s.crashed = s.crashed | hit
        s.has_impact = s.has_impact & ~p
        s.lane = torch.where(p, self._closest_lane(s.x, s.y, s.heading), s.lane)

    def _closest_lane(self, x, y, heading):
        """`RoadNetwork.get_closest_lane_index(position, heading)`: first lane of least distance-with-heading."""
        angle = self._wrap_to_pi(heading - 0.0).abs()
        past_end = _py_max(x - LANE_LENGTH, torch.zeros_like(x))
        before_start = _py_max(0 - x, torch.zeros_like(x))
        lateral = (y[..., None] - self.lane_y).abs()
        distance = ((lateral + past_end[..., None]) + before_start[..., None]) + 1.0 * angle[..., None]
        return torch.argmin(distance, dim=-1)

    def _collide(self, s: State) -> None:
        """`Road.step`, second part: `handle_collisions` for every pair i < j, in list order."""
        n = self.n
        dx = s.x[:, None, :] - s.x[:, :, None]
        dy = s.y[:, None, :] - s.y[:, :, None]
        reach = (DIAGONAL + DIAGONAL) / 2 + s.speed[:, :, None] * self.dt
        pair = s.present[:, :, None] & s.present[:, None, :] & (self.col[:, None] < self.col[None, :])
        # Vehicles more than reach + 1 m apart along x or y are farther than reach: the exact distance test
        # below only runs on the few remaining pairs.
        near = pair & (dx.abs() <= reach + 1) & (dy.abs() <= reach + 1)
        b, i, j = torch.nonzero(near, as_tuple=True)
        if b.numel() == 0:
            return
        dx, dy, reach = dx[b, i, j], dy[b, i, j], reach[b, i, 0]
        keep = ~(self.m.norm2(dx, dy) > reach)
        b, i, j = b[keep], i[keep], j[keep]
        if b.numel() == 0:
            return
        cos_h, sin_h = self.m.cos(s.heading), self.m.sin(s.heading)

        def displacement(k):
            return s.speed[b, k] * cos_h[b, k] * self.dt, s.speed[b, k] * sin_h[b, k] * self.dt

        ax, ay = self.m.corners(cos_h[b, i], sin_h[b, i], s.x[b, i], s.y[b, i])
        bx, by = self.m.corners(cos_h[b, j], sin_h[b, j], s.x[b, j], s.y[b, j])
        dax, day = displacement(i)
        dbx, dby = displacement(j)
        centre_dx = _div(((ax[:, 0] + ax[:, 1]) + ax[:, 2]) + ax[:, 3], 4) - _div(((bx[:, 0] + bx[:, 1]) + bx[:, 2]) + bx[:, 3], 4)
        centre_dy = _div(((ay[:, 0] + ay[:, 1]) + ay[:, 2]) + ay[:, 3], 4) - _div(((by[:, 0] + by[:, 1]) + by[:, 2]) + by[:, 3], 4)
        # The normals of the 8 edges (polygon a's, then b's) and every dot product the test needs, at once;
        # the loop below only follows highway-env's order of comparisons.
        nx = torch.cat([-ay.roll(-1, 1) + ay, -by.roll(-1, 1) + by], 1)
        ny = torch.cat([ax.roll(-1, 1) - ax, bx.roll(-1, 1) - bx], 1)
        norm = self.m.norm2(nx, ny)
        nx, ny = _div(nx, norm), _div(ny, norm)
        proj_a = self.m.dot2(ax[:, None, :], ay[:, None, :], nx[..., None], ny[..., None])
        proj_b = self.m.dot2(bx[:, None, :], by[:, None, :], nx[..., None], ny[..., None])
        velocity = self.m.dot2(nx, ny, (dax - dbx)[:, None], (day - dby)[:, None])
        outward = self.m.dot2(centre_dx[:, None], centre_dy[:, None], nx, ny) > 0
        intersecting = torch.ones_like(b, dtype=torch.bool)
        will = torch.ones_like(intersecting)
        min_distance = torch.full_like(dax, math.inf)
        axis_x, axis_y = torch.zeros_like(dax), torch.zeros_like(dax)
        for m in range(8):
            min_a, max_a = proj_a[:, m].amin(-1), proj_a[:, m].amax(-1)
            min_b, max_b = proj_b[:, m].amin(-1), proj_b[:, m].amax(-1)
            gap = torch.where(min_a < min_b, min_b - max_a, min_a - max_b)
            intersecting = intersecting & ~(gap > 0)
            velocity_projection = velocity[:, m]
            min_a = torch.where(velocity_projection < 0, min_a + velocity_projection, min_a)
            max_a = torch.where(velocity_projection < 0, max_a, max_a + velocity_projection)
            gap = torch.where(min_a < min_b, min_b - max_a, min_a - max_b)
            will = will & ~(gap > 0)
            closer = gap.abs() < min_distance
            min_distance = torch.where(closer, gap.abs(), min_distance)
            axis_x = torch.where(closer, torch.where(outward[:, m], nx[:, m], -nx[:, m]), axis_x)
            axis_y = torch.where(closer, torch.where(outward[:, m], ny[:, m], -ny[:, m]), axis_y)

        # Impacts: assigned, not added, so each vehicle keeps the one of its last pair in loop order.
        w = will.nonzero(as_tuple=True)[0]
        if w.numel():
            tx, ty = min_distance[w] * axis_x[w], min_distance[w] * axis_y[w]
            rows = torch.cat([b[w], b[w]])
            who = torch.cat([i[w], j[w]])
            order = torch.cat([i[w] * n + j[w]] * 2)
            imp_x = torch.cat([_div(tx, 2), _div(-tx, 2)])
            imp_y = torch.cat([_div(ty, 2), _div(-ty, 2)])
            last = torch.full((s.batch * n,), -1, dtype=torch.int64, device=self.device)
            last = last.scatter_reduce(0, rows * n + who, order, reduce="amax")
            keep = order == last[rows * n + who]
            s.impact_x[rows[keep], who[keep]] = imp_x[keep]
            s.impact_y[rows[keep], who[keep]] = imp_y[keep]
            s.has_impact[rows[keep], who[keep]] = True
        hit = intersecting.nonzero(as_tuple=True)[0]
        s.crashed[b[hit], i[hit]] = True
        s.crashed[b[hit], j[hit]] = True
