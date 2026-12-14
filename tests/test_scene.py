"""The spawned scenes are the ones highway-v0 creates: same numpy draws, same order, every field equal."""
import numpy as np
import pytest

from hgpu.scene import SceneSpawner
from src.config import load_config
from src.envs.make_env import EnvSpec, make_env
from tests.helpers import scene_from_road

FIELDS = ("x", "y", "heading", "speed", "lane", "target_lane", "target_speed", "delta", "timer")


def assert_scene_equal(ours, ref) -> None:
    assert ours.n == ref.n
    assert ours.speed_index == ref.speed_index
    for f in FIELDS:
        a, b = getattr(ours, f), getattr(ref, f)
        assert np.array_equal(a, b, equal_nan=True), (f, a, b)


@pytest.mark.parametrize("density", ["low", "medium", "high", "mixed"])
def test_spawned_scenes_are_the_highway_v0_resets(density):
    cfg = load_config()
    env = make_env(EnvSpec(density, "default", False, "kinematics"), cfg)
    spawner = SceneSpawner(cfg, density)
    for k in range(25):
        seed = 1000 + k if k % 8 == 0 else None   # seeded resets and the unseeded ones that follow them
        env.reset(seed=seed)
        scene = spawner.reset(seed=seed)
        assert spawner.current_density == env.current_density
        assert_scene_equal(scene, scene_from_road(env.unwrapped.road))


def test_a_first_reset_without_a_seed_is_refused():
    with pytest.raises(ValueError, match="seed"):
        SceneSpawner(load_config(), "medium").reset()
