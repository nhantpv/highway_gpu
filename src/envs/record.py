"""Action constants and the per-step record measured from the simulator."""
from dataclasses import dataclass

LANE_LEFT, IDLE, LANE_RIGHT, FASTER, SLOWER = 0, 1, 2, 3, 4
ACTION_NAMES = ("LANE_LEFT", "IDLE", "LANE_RIGHT", "FASTER", "SLOWER")
SHIELD_REASONS = ("lane_change_blocked", "faster_blocked", "emergency_brake")


@dataclass(frozen=True)
class StepRecord:
    t: int
    x: float
    dx: float
    speed: float
    v_long: float
    lane: int
    target_lane: int
    target_speed: float
    crashed: bool
    front_gap: float
    front_ttc: float
    proposed_action: int
    executed_action: int
    shield_reason: str
    lane_changed: bool
    speed_changed: bool
    env_reward: float
    crash_partner: str
