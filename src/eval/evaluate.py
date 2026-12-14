"""Run evaluation episodes and turn each one into a row of safety, behaviour and reward metrics."""
import time
from typing import Sequence

import numpy as np
import pandas as pd

from src.config import ProjectConfig
from src.envs.make_env import EnvSpec, make_env
from src.envs.record import ACTION_NAMES, LANE_LEFT, LANE_RIGHT, SHIELD_REASONS, StepRecord
from src.envs.rewards import reward_value

SCORING_REWARDS = ("default", "A", "B", "C")
TTC_CAP = 10.0
GAP_CAP = 200.0
REVERSAL_WINDOW = 3


def episode_columns(cfg: ProjectConfig) -> list[str]:
    cols = ["eval_seed", "steps", "crashed", "mean_speed", "progress", "mean_front_gap", "min_ttc"]
    cols += [f"near_{t:g}" for t in cfg.thresholds]
    cols += ["lane_changes", "lane_reversals"]
    cols += [f"act_{name}" for name in ACTION_NAMES]
    cols += ["interventions"] + [f"int_{r}" for r in SHIELD_REASONS]
    cols += ["return_train"]
    for r in SCORING_REWARDS:
        cols += [f"return_{r}", f"rps_{r}"]
    cols += ["infer_ms", "crash_partner", "crash_lane_change", "last_actions"]
    return cols


def _lane_reversals(records: Sequence[StepRecord]) -> int:
    count, previous = 0, None
    for r in records:
        if not r.lane_changed or r.executed_action not in (LANE_LEFT, LANE_RIGHT):
            continue
        if previous is not None and r.executed_action != previous[1] and r.t - previous[0] <= REVERSAL_WINDOW:
            count += 1
        previous = (r.t, r.executed_action)
    return count


def episode_row(records: Sequence[StepRecord], env_return: float, infer_ms: float, eval_seed: int,
                cfg: ProjectConfig) -> dict:
    n, last = len(records), records[-1]
    row = {
        "eval_seed": int(eval_seed),
        "steps": n,
        "crashed": bool(last.crashed),
        "mean_speed": float(np.mean([r.speed for r in records])),
        "progress": float(sum(r.dx for r in records)),
        "mean_front_gap": float(np.mean([min(r.front_gap, GAP_CAP) for r in records])),
        "min_ttc": float(min(min(r.front_ttc for r in records), TTC_CAP)),
    }
    for t in cfg.thresholds:
        row[f"near_{t:g}"] = sum(r.front_ttc < t for r in records)
    row["lane_changes"] = sum(r.lane_changed for r in records)
    row["lane_reversals"] = _lane_reversals(records)
    for i, name in enumerate(ACTION_NAMES):
        row[f"act_{name}"] = sum(r.proposed_action == i for r in records)
    row["interventions"] = sum(r.shield_reason != "" for r in records)
    for reason in SHIELD_REASONS:
        row[f"int_{reason}"] = sum(r.shield_reason == reason for r in records)
    row["return_train"] = float(env_return)
    for name in SCORING_REWARDS:
        total = float(sum(reward_value(cfg.rewards[name], r, cfg.ttc_threshold) for r in records))
        row[f"return_{name}"] = total
        row[f"rps_{name}"] = total / n
    row["infer_ms"] = float(infer_ms)
    row["crash_partner"] = last.crash_partner
    row["crash_lane_change"] = bool(last.lane != last.target_lane or any(r.lane_changed for r in records[-2:]))
    row["last_actions"] = ">".join(ACTION_NAMES[r.executed_action] for r in records[-3:])
    return row


def rollout(env, policy, seed: int) -> tuple[list[StepRecord], float, float]:
    if hasattr(policy, "reset"):
        policy.reset(seed)
    obs, _ = env.reset(seed=seed)
    records, env_return, times = [], 0.0, []
    done = False
    while not done:
        start = time.perf_counter()
        action = policy(obs, env)
        times.append(time.perf_counter() - start)
        obs, reward, terminated, truncated, info = env.step(action)
        records.append(info["record"])
        env_return += reward
        done = terminated or truncated
    return records, env_return, 1000.0 * float(np.mean(times))


def evaluate(policy, spec: EnvSpec, cfg: ProjectConfig, seeds: Sequence[int],
             overrides: dict | None = None) -> pd.DataFrame:
    env = make_env(spec, cfg, overrides=overrides)
    rows = []
    for seed in seeds:
        records, env_return, infer_ms = rollout(env, policy, int(seed))
        rows.append(episode_row(records, env_return, infer_ms, int(seed), cfg))
    env.close()
    return pd.DataFrame(rows, columns=episode_columns(cfg))
