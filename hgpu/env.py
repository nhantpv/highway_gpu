"""The project's `DrivingEnv` (src/envs/make_env.py) around highway-v0, for a batch of slots.

Each slot is one environment with its own `EnvSpec` (density, reward, shield, penalty); all slots of a batch share
the observation type. Per step and slot it returns what `DrivingEnv.step` returns: the flat float32 observation,
the reward, terminated, truncated, and the step record as [B] tensors. Every value is computed with the same
floating-point operations as the reference (see hgpu/sim.py), so in exact mode they are equal bit for bit:

* highway-v0: `KinematicObservation`, `OccupancyGridObservation`, `HighwayEnv._reward`, termination on crash,
  truncation at `duration`;
* the project: `apply_shield` (src/envs/shield.py), `front_neighbor`/`lane_neighbors` (src/envs/ttc.py), the
  `StepRecord`, `crash_partner_position`, `reward_value` (src/envs/rewards.py) and the intervention penalty.
"""
from __future__ import annotations

import inspect
import math

import numpy as np
import torch
from highway_env import utils as highway_utils
from highway_env.envs.common.action import DiscreteMetaAction
from highway_env.envs.common.observation import KinematicObservation, OccupancyGridObservation
from highway_env.envs.highway_env import HighwayEnv

from hgpu.scene import SceneSpawner, level_config
from hgpu.sim import (F64, IDLE, LANE_LEFT, LANE_RIGHT, FASTER, SLOWER, LENGTH, WIDTH, LANE_LENGTH, VEHICLE_LENGTH,
                      MAX_SPEED, LANE_WIDTH, Simulator, State, _div, _clip, _py_max, _py_min, py_sum)
from src.config import ProjectConfig
from src.envs.make_env import MIXED_LEVELS, EnvSpec
from src.envs.rewards import _range as reward_range

REASONS = ("", "lane_change_blocked", "faster_blocked", "emergency_brake")
PARTNERS = ("", "front", "rear", "side")
PERCEPTION_DISTANCE = 5.0 * MAX_SPEED
INF = math.inf

# highway-v0 settings by how the batch reproduces them; any other setting must keep HighwayEnv's default
DRAWING = {"centering_position", "offscreen_rendering", "real_time_rendering", "render_agent", "scaling",
           "screen_height", "screen_width", "show_trajectories"}
NOT_A_REWARD_TERM = {"lane_change_reward"}      # highway-v0's _rewards has no lane-change term
PER_SLOT = {"vehicles_count", "vehicles_density", "initial_lane_id", "ego_spacing", "controlled_vehicles"}  # scene
SHARED = {"lanes_count", "duration", "simulation_frequency", "collision_reward", "high_speed_reward",
          "right_lane_reward", "reward_speed_range", "normalize_reward"}     # read once for the whole batch
OBSERVATIONS = {"Kinematics": KinematicObservation, "OccupancyGrid": OccupancyGridObservation}


def unsupported_settings(cfg: ProjectConfig, levels: set[str], obs_kind: str, mixed: bool = False) -> list[str]:
    """The settings of these density levels and this observation that the batch would not reproduce."""
    defaults = HighwayEnv.default_config()
    confs = [level_config(cfg, lv) for lv in sorted(levels)]
    out = []
    if mixed:   # DrivingEnv merges each episode's level into the last config: a setting of some levels carries over
        for key in sorted(PER_SLOT):
            where = [lv for lv in MIXED_LEVELS if key in cfg.densities[lv]]
            if where and len(where) < len(MIXED_LEVELS):
                out.append(f"{key} is set in the density levels {where} only: a mixed slot of DrivingEnv keeps it "
                           f"in the next episodes")
        where = [lv for lv in MIXED_LEVELS if "observation" in cfg.densities[lv]]
        if where:
            out.append(f"observation is set in the density levels {where}: at each reset a mixed slot of DrivingEnv "
                       f"observes with it instead of the run's observation")
    for key in sorted(confs[0]):
        if key in DRAWING | NOT_A_REWARD_TERM | PER_SLOT | {"observation"}:
            continue
        values = [c[key] for c in confs]
        if key in SHARED:   # read from one level: equal values of other types (1, 1.0) can add up differently
            if any(v != values[0] or repr(v) != repr(values[0]) for v in values):
                out.append(f"{key} differs between the density levels {sorted(levels)}, in value or in type")
        elif key == "action":
            if any(_action_value(v) != _action_value(defaults[key]) for v in values):
                out.append(f"action: only highway-v0's default {defaults[key]!r} is reproduced")
        elif any(v != defaults[key] for v in values):
            out.append(f"{key}: only highway-v0's default {defaults[key]!r} is reproduced")
    if any(c["controlled_vehicles"] != 1 for c in confs):   # highway-v0 runs more; the batch has one ego
        out.append("controlled_vehicles: only 1 is reproduced")
    ob = cfg.observations[obs_kind]
    cls = OBSERVATIONS[ob["type"]]
    params = inspect.signature(cls.__init__).parameters
    lanes = confs[0]["lanes_count"]
    for key, value in ob.items():
        if cls is KinematicObservation and key == "vehicles_count":
            if not isinstance(value, int) or value < 1:   # 0 is degenerate in highway-v0, a float fails there
                out.append("observation vehicles_count: only a whole number of at least 1 is reproduced")
            continue
        if key == "type":
            continue
        used, default = (_observation_value(cls, key, v, lanes) for v in (value, params[key].default))
        if used != default:
            out.append(f"observation {key}: only highway-v0's default {default!r} is reproduced")
    return out


def _normaliser(spec) -> float | None:
    """What src.envs.rewards divides a weighted reward by (None: no normalisation)."""
    lo, hi = reward_range(spec.weights)
    return {"affine01": hi - lo, "scale": max(abs(lo), hi)}.get(spec.normalize)


def _action_value(action: dict) -> dict:
    """The action settings highway-env uses: a DiscreteMetaAction's parameters with their defaults filled in, so
    that one written out with those defaults compares equal to highway-v0's."""
    if not isinstance(action, dict) or action.get("type") != "DiscreteMetaAction":
        return action
    params = inspect.signature(DiscreteMetaAction.__init__).parameters
    filled = {k: p.default for k, p in params.items() if p.default is not inspect.Parameter.empty}
    return {**filled, **action}


def _observation_value(cls, key: str, value, lanes):
    """The value highway-env's observation uses for an option. Several default to None and fall back on class
    constants (Kinematics features on any empty value), or, for features_range, on ranges set at the first
    observation."""
    if key == "features":
        return (value or cls.FEATURES) if cls is KinematicObservation else (cls.FEATURES if value is None else value)
    if key in ("grid_size", "grid_step"):
        return getattr(cls, key.upper()) if value is None else value
    if key == "features_range" and not value:
        speed = [-2 * MAX_SPEED, 2 * MAX_SPEED]
        if cls is KinematicObservation:
            return {"x": [-5.0 * MAX_SPEED, 5.0 * MAX_SPEED], "y": [-LANE_WIDTH * lanes, LANE_WIDTH * lanes],
                    "vx": speed, "vy": speed}
        return {"vx": speed, "vy": speed}
    return value


def _on_the_road(scene) -> bool:
    """The scene's vehicles have finite positions, headings and speeds, along the road. A density or spacing that
    puts them elsewhere makes highway-v0 fail (NaN positions) or leaves what the batch was verified on."""
    values = np.concatenate([scene.x, scene.y, scene.heading, scene.speed])
    return bool(np.isfinite(values).all() and (scene.x >= 0).all() and (scene.x <= LANE_LENGTH).all())


def _float(x):
    """A setting as highway-env's arithmetic with a float sees it: a bool or an int converted as Python and numpy
    convert it; anything else, such as the text PyYAML makes of 4e-1, fails with a TypeError as it does there."""
    return x * 1.0


def _lmap(v, x, y):
    """`utils.lmap` with highway-env's operation order. The differences of the range ends are Python arithmetic, as
    there; a number meeting the float `v` becomes a float as it does there."""
    return y[0] + _div((v - _float(x[0])) * _float(y[1] - y[0]), _float(x[1] - x[0]))


def _clip01(v):
    """`rewards._clip01`: min(1.0, max(0.0, v))."""
    return _py_min(torch.full_like(v, 1.0), _py_max(torch.zeros_like(v), v))


class BatchEnv:
    def __init__(self, cfg: ProjectConfig, specs: list[EnvSpec], device: str | torch.device = "cpu",
                 exact: bool = True):
        if len({sp.obs for sp in specs}) != 1:
            raise ValueError("all slots of a batch need the same observation type")
        self.cfg, self.specs = cfg, list(specs)
        self.obs_kind = specs[0].obs
        obs_type = cfg.observations[self.obs_kind]["type"]
        if obs_type not in OBSERVATIONS:
            raise ValueError(f"unsupported observation type {obs_type}")
        self.kinematics = obs_type == "Kinematics"
        self.device = torch.device(device)
        levels = {lv for sp in specs for lv in (MIXED_LEVELS if sp.density == "mixed" else (sp.density,))}
        mixed = any(sp.density == "mixed" for sp in specs)
        problems = unsupported_settings(cfg, levels, self.obs_kind, mixed)
        if problems:
            raise ValueError("settings this batch does not reproduce (train these runs with src.train): "
                             + "; ".join(problems))
        base = level_config(cfg, min(levels))
        # After the refusals each level's config is the one DrivingEnv uses. Draw the levels in the order highway-v0
        # fails: a mixed DrivingEnv is built on the medium level, whose reset also computes the speed reward term.
        for k, lv in enumerate(sorted(levels, key=lambda lv: (not (mixed and lv == "medium"), lv))):
            scene = SceneSpawner.check_level(cfg, lv)
            if k == 0:
                highway_utils.lmap(np.float64(0.0), base["reward_speed_range"], [0, 1])
            if not _on_the_road(scene):
                raise ValueError(f"settings this batch does not reproduce (train these runs with src.train): the "
                                 f"density level {lv} places vehicles off the road or at non-finite positions "
                                 f"(vehicles_density, ego_spacing)")
        # src.envs.rewards divides by zero at the first step with these rewards (no weight below or above 0)
        self.divides_by_zero = [name for name in sorted({sp.reward for sp in specs})
                                if cfg.rewards[name].kind == "weighted" and _normaliser(cfg.rewards[name]) == 0]
        self.obs_count = int(cfg.observations[self.obs_kind].get("vehicles_count", 5)) if self.kinematics else 0
        n_max = max(max(max(int(level_config(cfg, lv)["vehicles_count"]), 0) + 1 for lv in levels),
                    self.obs_count)   # the ego and the others; Kinematics pads with absent vehicles to its count
        self.lanes = int(base["lanes_count"])
        self.sim = Simulator(n_max, self.lanes, self.device, exact, base["simulation_frequency"], base["policy_frequency"])
        self.m = self.sim.m
        self.duration = base["duration"]
        self.base = base
        self.spawners = [SceneSpawner(cfg, sp.density) for sp in specs]
        self.state: State | None = None
        self.t = torch.zeros(len(specs), dtype=torch.int64, device=self.device)
        self.shield = torch.tensor([sp.shield for sp in specs], device=self.device)
        self.penalty = torch.tensor([float(sp.penalty) for sp in specs], dtype=F64, device=self.device)
        self.reward_names = sorted({sp.reward for sp in specs})
        self.reward_slot = torch.tensor([self.reward_names.index(sp.reward) for sp in specs], device=self.device)
        if self.kinematics:
            self.obs_dim = self.obs_count * 5
        else:
            self.obs_dim = 4 * 11 * 11

    @property
    def batch(self) -> int:
        return len(self.specs)

    @property
    def current_density(self) -> list[str]:
        return [sp.current_density for sp in self.spawners]

    # ---------------------------------------------------------------------------------------------- resets
    def reset(self, seeds: list[int | None]) -> torch.Tensor:
        scenes = [sp.reset(seed=s) for sp, s in zip(self.spawners, seeds)]
        self.state = self.sim.load(scenes)
        self.t.zero_()
        return self._observe(self.state)

    def reset_slots(self, rows: list[int], seeds: list[int | None]) -> torch.Tensor:
        """New episodes in some slots; returns their observations ([len(rows), obs_dim])."""
        scenes = [self.spawners[b].reset(seed=s) for b, s in zip(rows, seeds)]
        self.sim.reset_rows(self.state, rows, scenes)
        idx = torch.as_tensor(rows, device=self.device, dtype=torch.int64)
        self.t[idx] = 0
        return self._observe(self.state)[idx]

    # ------------------------------------------------------------------------------------------- the ego
    def _lane_neighbours(self, s: State, lane, cos_h):
        """`ttc.lane_neighbors(road, ego, lane)`: (gap, ttc) of the front and rear neighbours, [B] each."""
        who = torch.zeros(s.batch, 1, dtype=torch.int64, device=self.device)
        front, rear = self.sim._neighbours(s, lane[:, None], who)
        front, rear = front[:, 0], rear[:, 0]
        x0 = s.x[:, 0]
        v_ego = s.speed[:, 0] * cos_h[:, 0]

        def describe(other, is_front):
            col = other.clamp(min=0)[:, None]
            distance = torch.gather(s.x, 1, col)[:, 0] - x0
            gap = distance.abs() - (LENGTH + LENGTH) / 2
            v_other = (torch.gather(s.speed, 1, col) * torch.gather(cos_h, 1, col))[:, 0]
            closing = v_ego - v_other if is_front else v_other - v_ego
            ttc = torch.where(closing <= 0, INF, torch.where(gap <= 0, 0.0, _div(gap, closing)))
            none = other < 0
            return torch.where(none, INF, gap), torch.where(none, INF, ttc)

        return describe(front, True), describe(rear, False)

    def _front_neighbour(self, s: State, cos_h):
        """`ttc.front_neighbor`: the lower (ttc, gap) of the current lane's and the target lane's front."""
        (gap, ttc), _ = self._lane_neighbours(s, s.lane[:, 0], cos_h)
        (gap_t, ttc_t), _ = self._lane_neighbours(s, s.target_lane[:, 0], cos_h)
        other = s.target_lane[:, 0] != s.lane[:, 0]
        better = other & ((ttc_t < ttc) | ((ttc_t == ttc) & (gap_t < gap)))
        return torch.where(better, gap_t, gap), torch.where(better, ttc_t, ttc)

    def _shield(self, s: State, action):
        """`shield.apply_shield` (S0 or S1): the executed action and the reason code."""
        sc = self.cfg.shield
        cos_h = self.m.cos(s.heading)
        front_gap, front_ttc = self._front_neighbour(s, cos_h)
        speed = s.speed[:, 0]
        headway = torch.where(speed > 0, _div(_py_max(front_gap, torch.zeros_like(front_gap)), speed), INF)
        lane_action = (action == LANE_LEFT) | (action == LANE_RIGHT)
        target = s.target_lane[:, 0]
        target_id = torch.clamp(target + torch.where(action == LANE_LEFT, -1, 1), 0, self.lanes - 1)
        has_target = lane_action & (target_id != target)
        (tf_gap, tf_ttc), (tr_gap, tr_ttc) = self._lane_neighbours(s, target_id, cos_h)

        executed = action.clone()
        reason = torch.zeros_like(action)
        unsafe = (tf_ttc < sc.ttc_threshold) | (tr_ttc < sc.ttc_threshold) | (tf_gap < sc.min_gap) | (tr_gap < sc.min_gap)
        blocked = has_target & unsafe
        lane_change_ok = has_target & ~unsafe
        executed = torch.where(blocked, IDLE, executed)
        reason = torch.where(blocked, 1, reason)
        faster = (executed == FASTER) & ((front_ttc < sc.ttc_threshold) | (headway < sc.thw_faster))
        executed = torch.where(faster, IDLE, executed)
        reason = torch.where(faster, 2, reason)
        ttc_emergency = (front_ttc < sc.ttc_emergency) & ~((sc.variant == "S1") & lane_change_ok)
        headway_emergency = (headway < sc.thw_emergency) & ~lane_change_ok
        brake = (ttc_emergency | headway_emergency) & (executed != SLOWER)
        executed = torch.where(brake, SLOWER, executed)
        reason = torch.where(brake, 3, reason)
        return executed, reason

    # ------------------------------------------------------------------------------------------------ step
    def step(self, action: torch.Tensor):
        if self.divides_by_zero:
            raise ZeroDivisionError(f"rewards {self.divides_by_zero}: the normalisation divides by zero, as "
                                    f"src.envs.rewards does at the first step")
        s = self.state
        action = action.to(self.device, torch.int64)
        executed, reason = action, torch.zeros_like(action)
        if bool(self.shield.any()):
            shielded, why = self._shield(s, action)
            executed = torch.where(self.shield, shielded, action)
            reason = torch.where(self.shield, why, reason)
        x_before = s.x[:, 0].clone()
        lane_before = s.target_lane[:, 0].clone()
        speed_before = s.target_speed[:, 0].clone()

        self.sim.step(s, executed)
        self.t += 1

        cos_h = self.m.cos(s.heading)
        env_reward = self._env_reward(s, cos_h)
        terminated = s.crashed[:, 0].clone()
        # highway-env's `time >= duration`, in Python: time is the step count as a float (policy_frequency 1)
        truncated = torch.tensor([float(t) >= self.duration for t in self.t.tolist()], device=self.device)
        front_gap, front_ttc = self._front_neighbour(s, cos_h)
        record = {
            "t": self.t.clone(), "x": s.x[:, 0].clone(), "dx": s.x[:, 0] - x_before, "speed": s.speed[:, 0].clone(),
            "v_long": s.speed[:, 0] * cos_h[:, 0], "lane": s.lane[:, 0].clone(),
            "target_lane": s.target_lane[:, 0].clone(), "target_speed": s.target_speed[:, 0].clone(),
            "crashed": terminated, "front_gap": front_gap, "front_ttc": front_ttc,
            "proposed_action": action, "executed_action": executed, "shield_reason": reason,
            "lane_changed": s.target_lane[:, 0] != lane_before, "speed_changed": s.target_speed[:, 0] != speed_before,
            "env_reward": env_reward, "crash_partner": self._crash_partner(s),
        }
        reward = self._reward(record)
        reward = torch.where(reason > 0, reward - self.penalty, reward)
        return self._observe(s), reward, terminated, truncated, record

    def _env_reward(self, s: State, cos_h):
        """`HighwayEnv._reward` for the ego."""
        c = self.base
        crashed = s.crashed[:, 0].to(F64)
        right_lane = _div(s.target_lane[:, 0].to(F64), float(max(self.lanes - 1, 1)))
        forward_speed = s.speed[:, 0] * cos_h[:, 0]
        high_speed = _clip(_lmap(forward_speed, c["reward_speed_range"], [0, 1]), 0, 1)
        on_road = self._on_road(s).to(F64)
        # `config * term` meets a Python or numpy float there, which converts the setting to a float
        reward = 0 + _float(c["collision_reward"]) * crashed
        reward = reward + _float(c["right_lane_reward"]) * right_lane
        reward = reward + _float(c["high_speed_reward"]) * high_speed
        reward = reward + _float(c.get("on_road_reward", 0)) * on_road
        if c["normalize_reward"]:
            reward = _lmap(reward, [c["collision_reward"], c["high_speed_reward"] + c["right_lane_reward"]], [0, 1])
        return reward * on_road

    def _on_road(self, s: State):
        """`Vehicle.on_road` of the ego: on its current lane, without margin."""
        lateral = s.y[:, 0] - self.sim.lane_y[s.lane[:, 0]]
        x = s.x[:, 0]
        return (lateral.abs() <= LANE_WIDTH / 2) & (-VEHICLE_LENGTH <= x) & (x < LANE_LENGTH + VEHICLE_LENGTH)

    def _crash_partner(self, s: State):
        """`crash_partner_position`: 0 none, 1 front, 2 rear, 3 side."""
        others = s.present & s.crashed & (self.sim.col > 0)
        dx, dy = s.x - s.x[:, :1], s.y - s.y[:, :1]
        distance = torch.where(others, self.m.norm2(dx, dy), INF)
        partner = torch.argmin(distance, dim=1, keepdim=True)
        lane_y = self.sim.lane_y[s.lane[:, 0]]
        lateral = (torch.gather(s.y, 1, partner)[:, 0] - lane_y) - (s.y[:, 0] - lane_y)
        ahead = torch.gather(s.x, 1, partner)[:, 0] - s.x[:, 0] > 0
        code = torch.where(lateral.abs() >= WIDTH, 3, torch.where(ahead, 1, 2))
        return torch.where(s.crashed[:, 0] & others.any(1), code, 0)

    def _reward(self, rec):
        """`rewards.reward_value` of each slot's reward."""
        out = torch.zeros(self.batch, dtype=F64, device=self.device)
        thr = self.cfg.ttc_threshold
        for k, name in enumerate(self.reward_names):
            spec = self.cfg.rewards[name]
            if spec.kind == "env":
                value = rec["env_reward"]
            else:
                ttc = torch.where(rec["front_ttc"] >= thr, 0.0, _div(thr - rec["front_ttc"], thr))
                terms = {
                    "speed": _clip01(_div(rec["v_long"] - 20.0, 10.0)),
                    "progress": _clip01(_div(rec["dx"], 30.0)),
                    "collision": rec["crashed"].to(F64),
                    "ttc": _clip01(ttc),
                    "lane_change": rec["lane_changed"].to(F64),
                    "speed_change": rec["speed_changed"].to(F64),
                }
                raw = py_sum([w * terms.get(term, torch.zeros_like(out)) for term, w in spec.weights.items()]) \
                    if spec.weights else torch.zeros_like(out)   # sum([]) is 0
                lo = sum(w for w in spec.weights.values() if w < 0)
                hi = sum(w for w in spec.weights.values() if w > 0)
                if spec.normalize == "affine01":
                    value = _div(raw - lo, hi - lo)
                elif spec.normalize == "scale":
                    value = _div(raw, max(abs(lo), hi))
                else:
                    value = raw
            out = torch.where(self.reward_slot == k, value, out)
        return out

    # ---------------------------------------------------------------------------------------- observations
    def _observe(self, s: State) -> torch.Tensor:
        return (self._kinematics(s) if self.kinematics else self._occupancy(s)).reshape(s.batch, -1)

    def _kinematics(self, s: State) -> torch.Tensor:
        """`KinematicObservation.observe`: ego row (absolute), then the closest vehicles ahead, relative."""
        cos_h, sin_h = self.m.cos(s.heading), self.m.sin(s.heading)
        vx, vy = s.speed * cos_h, s.speed * sin_h
        dx, dy = s.x - s.x[:, :1], s.y - s.y[:, :1]
        close = s.present & (self.sim.col > 0) & (self.m.norm2(dx, dy) < PERCEPTION_DISTANCE) \
            & (-2 * LENGTH < dx)
        key = torch.where(close, dx.abs(), INF)
        order = torch.sort(key, dim=1, stable=True).indices[:, :self.obs_count - 1]
        chosen = torch.gather(close, 1, order)
        g = lambda t: torch.gather(t, 1, order)  # noqa: E731
        ego = torch.stack([torch.ones_like(s.x[:, 0]), s.x[:, 0], s.y[:, 0], vx[:, 0], vy[:, 0]], -1)[:, None, :]
        rows = torch.stack([torch.ones_like(g(s.x)), g(s.x) - s.x[:, :1], g(s.y) - s.y[:, :1],
                            g(vx) - vx[:, :1], g(vy) - vy[:, :1]], -1)
        table = torch.cat([ego, rows], 1)
        lanes = float(LANE_WIDTH * self.lanes)
        ranges = ([-5.0 * MAX_SPEED, 5.0 * MAX_SPEED], [-lanes, lanes], [-2 * MAX_SPEED, 2 * MAX_SPEED],
                  [-2 * MAX_SPEED, 2 * MAX_SPEED])
        cols = [table[..., 0]] + [_clip(_lmap(table[..., k + 1], r, [-1, 1]), -1, 1) for k, r in enumerate(ranges)]
        table = torch.stack(cols, -1)
        present = torch.cat([torch.ones(s.batch, 1, dtype=torch.bool, device=self.device), chosen], 1)  # ego row
        return torch.where(present[..., None], table, 0.0).to(torch.float32)

    def _occupancy(self, s: State) -> torch.Tensor:
        """`OccupancyGridObservation.observe` with its defaults: presence, vx, vy, on_road on 11 x 11 cells of 5 m."""
        B, n = s.batch, self.sim.n
        size, step, cells = 5.5 * 5, 5, 11
        cos_h, sin_h = self.m.cos(s.heading), self.m.sin(s.heading)
        vx, vy = s.speed * cos_h, s.speed * sin_h
        rel_x, rel_y = s.x - s.x[:, :1], s.y - s.y[:, :1]
        vrange = [-2 * MAX_SPEED, 2 * MAX_SPEED]
        values = torch.stack([torch.ones_like(s.x), _lmap(vx - vx[:, :1], vrange, [-1, 1]),
                              _lmap(vy - vy[:, :1], vrange, [-1, 1])], 0)            # [3, B, n]
        cx = torch.floor(_div(rel_x - (-size), step)).to(torch.int64)
        cy = torch.floor(_div(rel_y - (-size), step)).to(torch.int64)
        inside = s.present & (0 <= cx) & (cx < cells) & (0 <= cy) & (cy < cells)
        grid = torch.full((4, B, cells * cells), math.nan, dtype=F64, device=self.device)
        # Vehicles are written last to first, so the first vehicle of a cell is the one kept.
        cell = cx * cells + cy
        owner = torch.where(inside, self.sim.col, n)
        first = torch.full((B, cells * cells), n, dtype=torch.int64, device=self.device)
        first = first.scatter_reduce(1, torch.where(inside, cell, 0), owner, reduce="amin")
        has = first < n
        pick = first.clamp(max=n - 1)
        for k in range(3):
            grid[k] = torch.where(has, torch.gather(values[k], 1, pick), grid[k])
        grid[3] = self._road_layer(s, size, step, cells)
        obs = torch.nan_to_num(_clip(grid, -1, 1))
        return obs.reshape(4, B, cells, cells).permute(1, 0, 2, 3).to(torch.float32)

    def _road_layer(self, s: State, size, step, cells):
        """`fill_road_layer_by_lanes`: waypoints every 5 m within 100 m of the ego, on every lane, as numpy's
        arange makes them (start, start + step, then start + i * (second - first))."""
        x0, y0 = s.x[:, 0], s.y[:, 0]
        start, stop = x0 - 100, x0 + 100
        count = torch.ceil(_div(stop - start, float(step))).to(torch.int64)
        k_max = int(count.max())
        i = torch.arange(k_max, device=self.device, dtype=F64)
        second = start + float(step)
        delta = second - start
        w = start[:, None] + i * delta[:, None]
        w[:, 0] = start
        if k_max > 1:
            w[:, 1] = second
        w = _clip(w, 0, LANE_LENGTH)
        valid = torch.arange(k_max, device=self.device) < count[:, None]
        layer = torch.full((s.batch, cells * cells), math.nan, dtype=F64, device=self.device)
        cx = torch.floor(_div((w - x0[:, None]) - (-size), step)).to(torch.int64)
        for lane in range(self.lanes):
            cy = torch.floor(_div((self.sim.lane_y[lane] - y0) - (-size), step)).to(torch.int64)[:, None].expand_as(cx)
            ok = valid & (0 <= cx) & (cx < cells) & (0 <= cy) & (cy < cells)
            idx = torch.where(ok, cx * cells + cy, 0)
            hit = torch.zeros_like(layer).scatter_add(1, idx, ok.to(F64)) > 0
            layer = torch.where(hit, 1.0, layer)
        return layer
