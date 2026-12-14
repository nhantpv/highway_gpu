"""Readers of a real highway-env road, for comparisons with the batched simulator."""
import numpy as np

from hgpu.scene import Scene, _scene


def scene_from_road(road) -> Scene:
    """The scene fields of a real highway-env road (ego first)."""
    rows, speed_index = [], None
    for i, v in enumerate(road.vehicles):
        if i == 0:
            speed_index = v.speed_index
        rows.append((v.position[0], v.position[1], v.heading, v.speed, v.lane_index[2], v.target_lane_index[2],
                     v.target_speed, getattr(v, "DELTA", np.nan) if i else np.nan,
                     getattr(v, "timer", np.nan) if i else np.nan))
    return _scene(rows, speed_index)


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
