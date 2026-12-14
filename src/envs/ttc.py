"""Gap and time-to-collision measured on the true simulator state."""
from dataclasses import dataclass

import numpy as np

INF = float("inf")


@dataclass(frozen=True)
class Neighbor:
    gap: float
    closing_speed: float
    ttc: float


NO_NEIGHBOR = Neighbor(INF, 0.0, INF)


def ttc_from_gap(gap: float, closing_speed: float) -> float:
    if closing_speed <= 0:
        return INF
    if gap <= 0:
        return 0.0
    return gap / closing_speed


def time_headway(gap: float, speed: float) -> float:
    """Seconds until the ego reaches where the front vehicle's rear is now; 0 when they overlap."""
    return max(gap, 0.0) / speed if speed > 0 else INF


def _longitudinal_speed(vehicle, lane, s: float) -> float:
    return float(vehicle.speed * np.cos(vehicle.heading - lane.heading_at(s)))


def lane_neighbors(road, ego, lane_index) -> tuple[Neighbor, Neighbor]:
    """Return (front, rear) neighbours of `ego` on `lane_index`."""
    lane = road.network.get_lane(lane_index)
    front, rear = road.neighbour_vehicles(ego, lane_index)
    s_ego = lane.local_coordinates(ego.position)[0]
    v_ego = _longitudinal_speed(ego, lane, s_ego)

    def describe(other, is_front: bool) -> Neighbor:
        if other is None:
            return NO_NEIGHBOR
        distance = ego.lane_distance_to(other, lane)
        gap = abs(distance) - (ego.LENGTH + other.LENGTH) / 2
        v_other = _longitudinal_speed(other, lane, lane.local_coordinates(other.position)[0])
        closing = v_ego - v_other if is_front else v_other - v_ego
        return Neighbor(float(gap), float(closing), ttc_from_gap(gap, closing))

    return describe(front, True), describe(rear, False)


def front_neighbor(road, ego) -> Neighbor:
    """Most dangerous front neighbour among the current lane and the target lane."""
    candidates = [lane_neighbors(road, ego, ego.lane_index)[0]]
    target = getattr(ego, "target_lane_index", ego.lane_index)
    if target != ego.lane_index:
        candidates.append(lane_neighbors(road, ego, target)[0])
    return min(candidates, key=lambda n: (n.ttc, n.gap))
