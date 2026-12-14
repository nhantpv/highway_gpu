"""Initial scenes of highway-v0, drawn exactly as `HighwayEnv._create_vehicles` draws them.

highway-v0 is deterministic after a reset: every random number of an episode is drawn while the vehicles are
created. So the batched simulator only needs the initial scenes, and these can be produced without building
highway-env vehicle objects: the same numpy Generator, the same calls in the same order, and highway-env's own
lane geometry.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from gymnasium.utils import seeding
from highway_env.envs.highway_env import HighwayEnv
from highway_env.road.road import RoadNetwork
from highway_env.vehicle.behavior import IDMVehicle
from highway_env.utils import near_split
from highway_env.vehicle.controller import MDPVehicle

from src.config import ProjectConfig
from src.envs.make_env import MIXED_LEVELS


@dataclass
class Scene:
    """One road at the start of an episode. Index 0 is the ego vehicle; delta and timer are NaN for it."""
    x: np.ndarray
    y: np.ndarray
    heading: np.ndarray
    speed: np.ndarray
    lane: np.ndarray
    target_lane: np.ndarray
    target_speed: np.ndarray
    delta: np.ndarray
    timer: np.ndarray
    speed_index: int

    @property
    def n(self) -> int:
        return len(self.x)


def _scene(rows: list[tuple], speed_index: int) -> Scene:
    cols = list(zip(*rows))
    f64 = [np.array(c, dtype=np.float64) for c in cols]
    return Scene(x=f64[0], y=f64[1], heading=f64[2], speed=f64[3], lane=np.array(cols[4], dtype=np.int64),
                 target_lane=np.array(cols[5], dtype=np.int64), target_speed=f64[6], delta=f64[7], timer=f64[8],
                 speed_index=int(speed_index))


def level_config(cfg: ProjectConfig, level: str) -> dict:
    """highway-v0's whole config for one density level: its defaults, then the project's settings. The observation
    is left out: DrivingEnv sets it per run (`ProjectConfig.env_config`)."""
    conf = {**HighwayEnv.default_config(), **cfg.env_base, **cfg.densities[level]}
    del conf["observation"]
    return conf


class SceneSpawner:
    """Draws the initial scenes of one environment slot, reset after reset, like `DrivingEnv` around highway-v0.

    A seeded reset re-seeds the generator (`gymnasium.Env.reset`); an unseeded one continues it. With density
    `mixed` the level is drawn first, from the wrapper's own generator, exactly as `DrivingEnv.reset` does.
    """

    def __init__(self, cfg: ProjectConfig, density: str):
        self.cfg, self.density = cfg, density
        self.current_density = "medium" if density == "mixed" else density
        self._level_rng = np.random.default_rng(0)
        self.rng: np.random.Generator | None = None
        lanes = level_config(cfg, self.current_density)["lanes_count"]   # the same in every level (BatchEnv checks)
        self.network = RoadNetwork.straight_road_network(lanes, speed_limit=30)   # a float fails as in highway-v0

    def config(self, level: str) -> dict:
        return level_config(self.cfg, level)

    @classmethod
    def check_level(cls, cfg: ProjectConfig, level: str) -> None:
        """Draw one scene of the level with a scratch generator. A setting highway-v0 fails on (a lane count that is
        not a whole number, a density of 0...) then fails here, when the batch is built, rather than at the first
        reset that draws the level, which in a mixed slot may come late in training. Only the first controlled
        vehicle's group is drawn: more controlled vehicles are a setting the batch refuses, not an error."""
        probe = cls(cfg, level)
        probe.rng = np.random.default_rng(0)
        probe._spawn(probe.config(level))

    def reset(self, seed: int | None = None) -> Scene:
        if self.density == "mixed":
            if seed is not None:
                self._level_rng = np.random.default_rng(seed)
            self.current_density = MIXED_LEVELS[int(self._level_rng.integers(len(MIXED_LEVELS)))]
        if seed is not None:
            self.rng = seeding.np_random(seed)[0]
        if self.rng is None:
            raise ValueError("the first reset of a slot needs a seed")
        conf = self.config(self.current_density)
        if len(near_split(conf["vehicles_count"], num_bins=conf["controlled_vehicles"])) != 1:   # as highway-v0
            raise ValueError("only one controlled vehicle is supported")
        return self._spawn(conf)

    def _create_random(self, positions: list, speed: float | None, lane_id: int | None, spacing: float):
        """`Vehicle.create_random`: the lane and speed draws, then the spacing behind the farthest vehicle."""
        rng, net = self.rng, self.network
        _from = rng.choice(list(net.graph.keys()))
        _to = rng.choice(list(net.graph[_from].keys()))
        _id = lane_id if lane_id is not None else rng.choice(len(net.graph[_from][_to]))
        lane = net.get_lane((_from, _to, _id))
        if speed is None:
            if lane.speed_limit is not None:
                speed = rng.uniform(0.7 * lane.speed_limit, 0.8 * lane.speed_limit)
            else:
                speed = rng.uniform(23, 25)
        default_spacing = 12 + 1.0 * speed
        offset = spacing * default_spacing * np.exp(-5 / 40 * len(net.graph[_from][_to]))
        x0 = np.max([lane.local_coordinates(p)[0] for p in positions]) if len(positions) else 3 * offset
        x0 += offset * rng.uniform(0.9, 1.1)
        return np.array(lane.position(x0, 0), dtype=np.float64), lane.heading_at(x0), speed

    def _spawn(self, conf: dict) -> Scene:
        per_controlled = near_split(conf["vehicles_count"], num_bins=conf["controlled_vehicles"])   # as highway-v0
        net, positions, rows = self.network, [], []
        position, heading, speed = self._create_random(positions, 25.0, conf["initial_lane_id"], conf["ego_spacing"])
        lane = net.get_closest_lane_index(position, heading)
        speed_index = MDPVehicle.speed_to_index_default(speed)   # MDPVehicle.__init__ with the default speeds
        target_speed = MDPVehicle.DEFAULT_TARGET_SPEEDS[speed_index]
        positions.append(position)
        rows.append((position[0], position[1], heading, speed, lane[2], lane[2], target_speed, np.nan, np.nan))
        for _ in range(per_controlled[0]):
            position, heading, speed = self._create_random(positions, None, None, 1 / conf["vehicles_density"])
            lane = net.get_closest_lane_index(position, heading)
            timer = (np.sum(position) * np.pi) % IDMVehicle.LANE_CHANGE_DELAY
            delta = self.rng.uniform(low=IDMVehicle.DELTA_RANGE[0], high=IDMVehicle.DELTA_RANGE[1])
            positions.append(position)
            rows.append((position[0], position[1], heading, speed, lane[2], lane[2], speed, delta, timer))
        return _scene(rows, speed_index)
