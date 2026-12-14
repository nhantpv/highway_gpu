"""Is the batched environment, on this machine and device, the highway-v0 of the reference machine?

`--record` (on the reference machine) runs the project's DrivingEnv around the real highway-v0 for a fixed set of
slots and actions and saves every observation (also after the resets that follow an episode end), reward, episode
end, step record and vehicle state in hgpu/reference.npz. Without it, the same slots and actions run in the batched
environment and every value must be equal, bit for bit (exact mode). It checks the batched environment against
the highway-v0 the project was calibrated with. highway-v0's own numbers depend on the C math library, which rounds
some sines, tangents and powers differently on Windows and Linux: on another operating system only --live can pass.

    python -m hgpu.selfcheck --device cuda          # against the reference machine; exit code 0 if all equal
    python -m hgpu.selfcheck --device cuda --live   # against highway-v0 on this machine, recorded first
    python -m hgpu.selfcheck --device cuda --fast   # how far fast mode drifts from the reference
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

from hgpu.env import PARTNERS, REASONS, BatchEnv
from src.config import load_config
from src.envs.make_env import EnvSpec, make_env

REFERENCE = Path(__file__).with_name("reference.npz")
ACTION_P = [0.15, 0.4, 0.15, 0.15, 0.15]
STEPS = 160
BATCHES = {
    "kin": ([EnvSpec("low", "default", False), EnvSpec("medium", "C", True), EnvSpec("high", "B", True, penalty=0.1),
             EnvSpec("mixed", "A", False), EnvSpec("medium", "C_scale", True, penalty=0.1)], [11, 12, 13, 14, 15]),
    "occ": ([EnvSpec("medium", "C", False, "occupancy"), EnvSpec("mixed", "default", True, "occupancy")], [21, 22]),
}
RECORD_FIELDS = ("x", "dx", "speed", "v_long", "target_speed", "front_gap", "front_ttc", "env_reward", "lane",
                 "target_lane", "proposed_action", "executed_action", "crashed", "lane_changed", "speed_changed",
                 "shield_reason", "crash_partner", "t")
VEHICLE_FIELDS = ("x", "y", "heading", "speed", "lane", "target_lane", "target_speed", "timer", "crashed", "impact_x",
                  "impact_y", "steering", "acceleration")
N_MAX = 71


def road_state(road) -> dict[str, np.ndarray]:
    """Every dynamic field of every vehicle of a real highway-env road (ego first)."""
    vs = road.vehicles

    def col(fn):
        return np.array([fn(v) for v in vs], dtype=np.float64)

    return {
        "x": col(lambda v: v.position[0]), "y": col(lambda v: v.position[1]),
        "heading": col(lambda v: v.heading), "speed": col(lambda v: v.speed),
        "lane": col(lambda v: v.lane_index[2]), "target_lane": col(lambda v: v.target_lane_index[2]),
        "target_speed": col(lambda v: v.target_speed),
        "timer": col(lambda v: getattr(v, "timer", np.nan) if v is not vs[0] else np.nan),
        "crashed": col(lambda v: v.crashed),
        "impact_x": col(lambda v: np.nan if v.impact is None else v.impact[0]),
        "impact_y": col(lambda v: np.nan if v.impact is None else v.impact[1]),
        "steering": col(lambda v: v.action["steering"]), "acceleration": col(lambda v: v.action["acceleration"]),
        "speed_index": np.array([vs[0].speed_index], dtype=np.float64),
    }


def _record_value(rec, field: str) -> float:
    value = getattr(rec, field)
    if field == "shield_reason":
        return float(REASONS.index(value))
    if field == "crash_partner":
        return float(PARTNERS.index(value))
    return float(value)


def record(path: Path = REFERENCE) -> None:
    """Run the real highway-v0 (through DrivingEnv) and save what the batched environment must reproduce."""
    cfg = load_config()
    out = {}
    for name, (specs, seeds) in BATCHES.items():
        B = len(specs)
        envs = [make_env(sp, cfg) for sp in specs]
        actions = np.random.default_rng(7).choice(5, size=(STEPS, B), p=ACTION_P)
        obs0 = np.stack([env.reset(seed=s)[0] for env, s in zip(envs, seeds)])
        obs = np.zeros((STEPS, B, obs0.shape[1]), np.float32)
        resets = np.zeros_like(obs)   # the observation of the reset after an episode ends
        reward, ends = np.zeros((STEPS, B)), np.zeros((STEPS, B, 2), bool)
        recs = np.zeros((STEPS, B, len(RECORD_FIELDS)))
        vehicles = np.full((STEPS, B, len(VEHICLE_FIELDS), N_MAX), np.nan)
        counts, speed_index = np.zeros((STEPS, B), np.int64), np.zeros((STEPS, B))
        for t in range(STEPS):
            for b, env in enumerate(envs):
                o, r, te, tr, info = env.step(int(actions[t, b]))
                obs[t, b], reward[t, b], ends[t, b] = o, r, (te, tr)
                recs[t, b] = [_record_value(info["record"], f) for f in RECORD_FIELDS]
                state = road_state(env.unwrapped.road)
                n = len(state["x"])
                counts[t, b], speed_index[t, b] = n, state["speed_index"][0]
                vehicles[t, b, :, :n] = [state[f] for f in VEHICLE_FIELDS]
                if te or tr:
                    resets[t, b] = env.reset()[0]
        out.update({f"{name}_actions": actions, f"{name}_obs0": obs0, f"{name}_obs": obs, f"{name}_resets": resets,
                    f"{name}_reward": reward,
                    f"{name}_ends": ends, f"{name}_records": recs, f"{name}_vehicles": vehicles,
                    f"{name}_counts": counts, f"{name}_speed_index": speed_index})
    np.savez_compressed(path, **out)


def _same(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a == b) | (np.isnan(a) & np.isnan(b))


def _differences(value: np.ndarray, expected: np.ndarray) -> tuple[int, float]:
    """How many values differ, and the largest absolute difference (infinite for a shape that differs)."""
    if value.shape != expected.shape:
        return 1, float("inf")
    same = _same(value, expected)
    if same.all():
        return 0, 0.0
    diff = np.abs(value - expected)[~same]
    return int((~same).sum()), float(np.nanmax(diff)) if np.isfinite(diff).any() else float("inf")


def check(device: str = "cpu", exact: bool = True, path: Path = REFERENCE) -> dict:
    """Replay the reference in the batched environment: per batch, the number of values that differ, the first
    one, and the largest absolute difference."""
    ref = np.load(path)
    cfg = load_config()
    report = {}
    for name, (specs, seeds) in BATCHES.items():
        env = BatchEnv(cfg, specs, device=device, exact=exact)
        obs0 = env.reset(seeds).cpu().numpy().astype(np.float64)
        bad, worst = _differences(obs0, ref[f"{name}_obs0"].astype(np.float64))
        first = "reset observation" if bad else None
        actions = ref[f"{name}_actions"]
        for t in range(actions.shape[0]):
            obs, reward, te, tr, rec = env.step(torch.as_tensor(actions[t]))
            got = {
                "observation": obs.cpu().numpy().astype(np.float64),
                "reward": reward.cpu().numpy(),
                "episode end": torch.stack([te, tr], 1).cpu().numpy().astype(np.float64),
                "step record": np.stack([rec[f].cpu().numpy().astype(np.float64) for f in RECORD_FIELDS], 1),
            }
            want = {"observation": ref[f"{name}_obs"][t].astype(np.float64), "reward": ref[f"{name}_reward"][t],
                    "episode end": ref[f"{name}_ends"][t].astype(np.float64),
                    "step record": ref[f"{name}_records"][t]}
            for b in range(len(specs)):
                n = int(ref[f"{name}_counts"][t, b])
                state = env.sim.read(env.state, b)
                got[f"vehicles {b}"] = np.stack([state[f] for f in VEHICLE_FIELDS])
                want[f"vehicles {b}"] = ref[f"{name}_vehicles"][t, b, :, :n]
                got[f"speed index {b}"] = state["speed_index"]
                want[f"speed index {b}"] = ref[f"{name}_speed_index"][t, b:b + 1]
            done = [b for b in range(len(specs)) if bool(te[b]) or bool(tr[b])]
            if done:
                got["reset observation"] = env.reset_slots(done, [None] * len(done)).cpu().numpy().astype(np.float64)
                want["reset observation"] = ref[f"{name}_resets"][t, done].astype(np.float64)
            for what, value in got.items():
                expected = want[what]
                n, largest = _differences(value, expected)
                if n:
                    bad, worst = bad + n, max(worst, largest)
                    shape = "" if value.shape == expected.shape else \
                        f" has shape {value.shape}, not {expected.shape}"
                    first = first or f"step {t}: {what}{shape}"
        report[name] = {"values_differing": bad, "first": first, "largest_difference": worst}
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--record", action="store_true", help="record the reference (on the reference machine)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--fast", action="store_true", help="check fast mode (reports the drift, never passes)")
    parser.add_argument("--live", action="store_true",
                        help="record highway-v0 on this machine first (in --scratch) and check against that")
    parser.add_argument("--scratch", default=".", help="where --live writes its recording")
    args = parser.parse_args(argv)
    if args.record:
        record()
        print(f"reference saved to {REFERENCE}")
        return 0
    path = REFERENCE
    if args.live:
        path = Path(args.scratch) / "live_reference.npz"
        record(path)
        print(f"highway-v0 of this machine recorded in {path}")
    report = check(args.device, exact=not args.fast, path=path)
    ok = True
    for name, r in report.items():
        status = "IDENTICAL" if r["values_differing"] == 0 else "DIFFERENT"
        ok &= r["values_differing"] == 0
        print(f"{name}: {status} on {args.device} ({'fast' if args.fast else 'exact'} mode): "
              f"{r['values_differing']} values differ, first at {r['first']}, largest difference "
              f"{r['largest_difference']:.3g}")
    which = "this machine's highway-v0" if args.live else "the reference highway-v0"
    print(f"PASS: bit-identical to {which}" if ok else f"FAIL: not bit-identical to {which}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
