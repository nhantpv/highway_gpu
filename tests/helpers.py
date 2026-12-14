"""Readers of a real highway-env road, for comparisons with the batched simulator."""
import numpy as np

from hgpu.scene import Scene, _scene
from hgpu.selfcheck import road_state  # noqa: F401  (used by the tests)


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
