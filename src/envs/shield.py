"""TTC safety shield with variants S0 and S1 (KHNC step 5, spec 6.2), plus a time-headway check (K2)."""
from dataclasses import dataclass

from src.envs.record import FASTER, IDLE, LANE_LEFT, LANE_RIGHT, SLOWER
from src.envs.ttc import Neighbor, front_neighbor, lane_neighbors, time_headway


@dataclass(frozen=True)
class ShieldConfig:
    variant: str
    ttc_threshold: float
    ttc_emergency: float
    min_gap: float
    thw_faster: float = 0.0  # time headway below which FASTER is blocked; 0 turns the check off
    thw_emergency: float = 0.0  # time headway below which IDLE/FASTER becomes SLOWER; 0 turns it off


@dataclass(frozen=True)
class ShieldInputs:
    action: int
    front: Neighbor
    target_front: Neighbor | None
    target_rear: Neighbor | None
    headway: float


def shield_decision(inp: ShieldInputs, cfg: ShieldConfig) -> tuple[int, str]:
    action, reason, lane_change_ok = inp.action, "", False
    if action in (LANE_LEFT, LANE_RIGHT) and inp.target_front is not None:
        unsafe = (inp.target_front.ttc < cfg.ttc_threshold or inp.target_rear.ttc < cfg.ttc_threshold
                  or inp.target_front.gap < cfg.min_gap or inp.target_rear.gap < cfg.min_gap)
        if unsafe:
            action, reason = IDLE, "lane_change_blocked"
        else:
            lane_change_ok = True
    if action == FASTER and (inp.front.ttc < cfg.ttc_threshold or inp.headway < cfg.thw_faster):
        action, reason = IDLE, "faster_blocked"
    ttc_emergency = inp.front.ttc < cfg.ttc_emergency and not (cfg.variant == "S1" and lane_change_ok)
    headway_emergency = inp.headway < cfg.thw_emergency and not lane_change_ok
    if (ttc_emergency or headway_emergency) and action != SLOWER:
        action, reason = SLOWER, "emergency_brake"
    return action, reason


def shield_inputs(road, ego, action: int) -> ShieldInputs:
    front = front_neighbor(road, ego)
    headway = time_headway(front.gap, ego.speed)
    if action not in (LANE_LEFT, LANE_RIGHT):
        return ShieldInputs(action, front, None, None, headway)
    _from, _to, lane_id = ego.target_lane_index
    n_lanes = len(road.network.graph[_from][_to])
    step = -1 if action == LANE_LEFT else 1
    target_id = min(max(lane_id + step, 0), n_lanes - 1)
    if target_id == lane_id:
        return ShieldInputs(action, front, None, None, headway)
    target_front, target_rear = lane_neighbors(road, ego, (_from, _to, target_id))
    return ShieldInputs(action, front, target_front, target_rear, headway)


def apply_shield(road, ego, action: int, cfg: ShieldConfig) -> tuple[int, str]:
    return shield_decision(shield_inputs(road, ego, action), cfg)
