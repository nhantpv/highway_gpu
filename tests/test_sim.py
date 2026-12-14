"""The batched simulator reproduces highway-v0 bit for bit: every field of every vehicle after every step."""
import dataclasses

import numpy as np
import pytest
import torch

from hgpu.scene import SceneSpawner
from hgpu.sim import Simulator
from src.config import load_config
from src.envs.make_env import EnvSpec, make_env
from tests.helpers import road_state

ACTION_P = [0.15, 0.4, 0.15, 0.15, 0.15]   # LANE_LEFT, IDLE, LANE_RIGHT, FASTER, SLOWER


def assert_same_state(sim_state: dict, ref: dict, where: str) -> None:
    for key, want in ref.items():
        got = sim_state[key]
        assert got.shape == want.shape, (where, key, got.shape, want.shape)
        bad = ~((got == want) | (np.isnan(got) & np.isnan(want)))
        assert not bad.any(), (where, key, np.flatnonzero(bad)[:5], got[bad][:5], want[bad][:5])


def run_against_highway(slots: list[tuple[str, int]], steps: int, action_seed: int, base: dict | None = None) -> None:
    cfg = load_config()
    cfg = dataclasses.replace(cfg, env_base={**cfg.env_base, **(base or {})})
    envs = [make_env(EnvSpec(d, "default", False, "kinematics"), cfg) for d, _ in slots]
    scenes = []
    for env, (density, seed) in zip(envs, slots):
        env.reset(seed=seed)
        scenes.append(SceneSpawner(cfg, density).reset(seed=seed))
    frequency = envs[0].unwrapped.config["simulation_frequency"]
    sim = Simulator(n_max=max(s.n for s in scenes), lanes=cfg.env_base["lanes_count"], device="cpu", exact=True,
                    simulation_frequency=frequency)
    state = sim.load(scenes)
    rng = np.random.default_rng(action_seed)
    alive = [True] * len(slots)
    for t in range(steps):
        actions = rng.choice(5, size=len(slots), p=ACTION_P)
        sim.step(state, torch.as_tensor(actions))
        for b, env in enumerate(envs):
            if not alive[b]:
                continue
            _, _, terminated, truncated, _ = env.unwrapped.step(int(actions[b]))
            assert_same_state(sim.read(state, b), road_state(env.unwrapped.road), f"slot {b} {slots[b]} step {t}")
            alive[b] = not (terminated or truncated)


def test_one_medium_episode_matches_highway_v0():
    run_against_highway([("medium", 7)], steps=40, action_seed=0)


def test_a_mixed_batch_matches_highway_v0_step_by_step():
    slots = [("low", 1), ("medium", 2), ("high", 3), ("high", 4), ("medium", 5), ("low", 6)]
    run_against_highway(slots, steps=40, action_seed=1)


@pytest.mark.parametrize("base", [{"lanes_count": 1}, {"lanes_count": 7},
                                  {"simulation_frequency": 5}, {"simulation_frequency": 30}])
def test_other_lane_counts_and_frequencies_match_highway_v0(base):
    """Settings the batch accepts that change the dynamics: one lane leaves MOBIL no side lane and clips every lane
    change, and another frequency changes the time step, the lane-change timers and the collision reach."""
    run_against_highway([("low", 11), ("medium", 12), ("high", 13)], steps=40, action_seed=2, base=base)


@pytest.mark.slow
@pytest.mark.parametrize("block", range(8))
def test_many_episodes_match_highway_v0(block):
    slots = [(("low", "medium", "high")[k % 3], 100 + 10 * block + k) for k in range(9)]
    run_against_highway(slots, steps=40, action_seed=block)


def test_not_zero_is_highway_envs_not_zero_in_float64():
    from highway_env import utils
    from hgpu.sim import _not_zero
    values = [0.005, -0.005, 0.0, -0.0, 0.01, -0.01, 0.02, -3.0]
    got = _not_zero(torch.tensor(values, dtype=torch.float64))
    assert got.dtype == torch.float64 and got.tolist() == [utils.not_zero(v) for v in values]


def test_a_nearly_stopped_vehicle_matches_highway_v0():
    """A live vehicle below 1 cm/s steers through not_zero(speed), which the episodes above never reach."""
    from tests.helpers import scene_from_road
    cfg = load_config()
    env = make_env(EnvSpec("medium", "default", False, "kinematics"), cfg)
    env.reset(seed=7)
    road = env.unwrapped.road
    road.vehicles[10].speed = 0.005
    road.vehicles[10].position[1] += 1e-6
    sim = Simulator(n_max=len(road.vehicles), lanes=4, device="cpu", exact=True)
    state = sim.load([scene_from_road(road)])
    for t in range(3):
        sim.step(state, torch.tensor([1]))
        env.unwrapped.step(1)
        assert_same_state(sim.read(state, 0), road_state(road), f"step {t}")
