"""Pure reward functions computed from a StepRecord (spec 6.2)."""
from dataclasses import dataclass
from typing import Mapping

from src.envs.record import StepRecord

TERMS = ("speed", "progress", "collision", "ttc", "lane_change", "speed_change")
NORMALIZE_MODES = ("affine01", "scale", "none")


@dataclass(frozen=True)
class RewardSpec:
    name: str
    kind: str
    weights: Mapping[str, float]
    normalize: str


def _clip01(v: float) -> float:
    return min(1.0, max(0.0, v))


def reward_terms(rec: StepRecord, ttc_threshold: float) -> dict[str, float]:
    ttc = 0.0 if rec.front_ttc >= ttc_threshold else (ttc_threshold - rec.front_ttc) / ttc_threshold
    return {
        "speed": _clip01((rec.v_long - 20.0) / 10.0),
        "progress": _clip01(rec.dx / 30.0),
        "collision": 1.0 if rec.crashed else 0.0,
        "ttc": _clip01(ttc),
        "lane_change": 1.0 if rec.lane_changed else 0.0,
        "speed_change": 1.0 if rec.speed_changed else 0.0,
    }


def _range(weights: Mapping[str, float]) -> tuple[float, float]:
    lo = sum(w for w in weights.values() if w < 0)
    hi = sum(w for w in weights.values() if w > 0)
    return lo, hi


def _normalize(raw: float, weights: Mapping[str, float], mode: str) -> float:
    lo, hi = _range(weights)
    if mode == "affine01":
        return (raw - lo) / (hi - lo)
    if mode == "scale":
        return raw / max(abs(lo), hi)
    return raw


def _combine(weights: Mapping[str, float], terms: Mapping[str, float], mode: str) -> float:
    raw = sum(w * terms.get(k, 0.0) for k, w in weights.items())
    return _normalize(raw, weights, mode)


def reward_range(spec: RewardSpec) -> tuple[float, float]:
    return _range(spec.weights)


def reward_value(spec: RewardSpec, rec: StepRecord, ttc_threshold: float) -> float:
    if spec.kind == "env":
        return rec.env_reward
    return _combine(spec.weights, reward_terms(rec, ttc_threshold), spec.normalize)


def sanity_row(spec: RewardSpec, env_base: Mapping) -> dict:
    """Describe a reward after normalisation, for table T5."""
    if spec.kind == "env":
        weights = {"speed": env_base["high_speed_reward"], "right_lane": env_base["right_lane_reward"],
                   "collision": env_base["collision_reward"]}
        mode = "affine01"
    else:
        weights, mode = dict(spec.weights), spec.normalize
    lo, hi = _range(weights)
    worst = {k: (1.0 if w < 0 and k != "collision" else 0.0) for k, w in weights.items()}
    best = {k: (1.0 if w > 0 else 0.0) for k, w in weights.items()}
    slow = {"speed": 0.0, "progress": 20.0 / 30.0, "right_lane": 0.0}
    step_min = _combine(weights, worst, mode)
    step_max = _combine(weights, best, mode)
    slow_step = _combine(weights, slow, mode)
    gain = weights.get("speed", 0.0) + weights.get("progress", 0.0)
    return {
        "step_min_noncrash": step_min,
        "step_max_noncrash": step_max,
        "slow_safe_step": slow_step,
        "slow_share_of_max": slow_step / step_max if step_max else float("nan"),
        "collision_cost_seconds": abs(weights.get("collision", 0.0)) / gain if gain else float("inf"),
        "always_nonnegative": bool(_normalize(lo, weights, mode) >= 0),
    }
