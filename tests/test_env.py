"""The batched environment reproduces the project's DrivingEnv around highway-v0, bit for bit: observations,
rewards, episode ends and step records, through seeded and unseeded resets."""
import dataclasses
import math

import numpy as np
import pytest
import torch

from hgpu.env import BatchEnv, PARTNERS, REASONS, unsupported_settings
from src.config import load_config
from src.envs.make_env import EnvSpec, make_env
from src.envs.rewards import RewardSpec

ACTION_P = [0.15, 0.4, 0.15, 0.15, 0.15]
FLOAT_FIELDS = ("x", "dx", "speed", "v_long", "target_speed", "front_gap", "front_ttc", "env_reward")
INT_FIELDS = ("lane", "target_lane", "proposed_action", "executed_action")
BOOL_FIELDS = ("crashed", "lane_changed", "speed_changed")


def same_float(a: float, b: float) -> bool:
    return a == b or (math.isnan(a) and math.isnan(b))


def check_step(b, t, rec_ref, rec, obs_ref, obs, rew_ref, rew, ends_ref, ends) -> None:
    where = f"slot {b} step {t}"
    assert obs.dtype == np.float32 and np.array_equal(obs, obs_ref), (where, "obs", np.flatnonzero(obs != obs_ref)[:5])
    assert same_float(rew, rew_ref), (where, "reward", rew, rew_ref)
    assert ends == ends_ref, (where, "ends", ends, ends_ref)
    for f in FLOAT_FIELDS:
        assert same_float(float(rec[f][b]), getattr(rec_ref, f)), (where, f, float(rec[f][b]), getattr(rec_ref, f))
    for f in INT_FIELDS + BOOL_FIELDS:
        assert int(rec[f][b]) == int(getattr(rec_ref, f)), (where, f, int(rec[f][b]), getattr(rec_ref, f))
    assert REASONS[int(rec["shield_reason"][b])] == rec_ref.shield_reason, (where, "reason")
    assert PARTNERS[int(rec["crash_partner"][b])] == rec_ref.crash_partner, (where, "partner")


def run_against_driving_env(specs: list[EnvSpec], seeds: list[int], steps: int, action_seed: int,
                            reseed_every_episode: bool = False, cfg=None) -> None:
    cfg = cfg or load_config()
    refs = [make_env(sp, cfg) for sp in specs]
    env = BatchEnv(cfg, specs, device="cpu", exact=True)
    obs = env.reset(seeds).numpy()
    for b, (ref, seed) in enumerate(zip(refs, seeds)):
        assert np.array_equal(obs[b], ref.reset(seed=seed)[0]), (b, "reset obs")
    rng = np.random.default_rng(action_seed)
    episode = [0] * len(specs)
    for t in range(steps):
        actions = rng.choice(5, size=len(specs), p=ACTION_P)
        obs, rew, terminated, truncated, rec = env.step(torch.as_tensor(actions))
        done = []
        for b, ref in enumerate(refs):
            o, r, te, tr, info = ref.step(int(actions[b]))
            check_step(b, t, info["record"], rec, o, obs[b].numpy(), r, float(rew[b]),
                       (te, tr), (bool(terminated[b]), bool(truncated[b])))
            if te or tr:
                done.append(b)
        if done:
            episode = [e + (b in done) for b, e in enumerate(episode)]
            new_seeds = [1000 * episode[b] + seeds[b] if reseed_every_episode else None for b in done]
            new_obs = env.reset_slots(done, new_seeds).numpy()
            for k, b in enumerate(done):
                assert np.array_equal(new_obs[k], refs[b].reset(seed=new_seeds[k])[0]), (b, t, "reset obs")


def test_default_reward_without_shield_matches():
    specs = [EnvSpec(d, "default", False) for d in ("low", "medium", "high")]
    run_against_driving_env(specs, [11, 12, 13], steps=90, action_seed=0)


def test_shield_rewards_and_penalty_match():
    specs = [EnvSpec("medium", "A", True), EnvSpec("high", "B", True, penalty=0.1), EnvSpec("low", "C", False),
             EnvSpec("medium", "C_scale", True, penalty=0.1), EnvSpec("high", "default", True)]
    run_against_driving_env(specs, [21, 22, 23, 24, 25], steps=90, action_seed=1)


def test_occupancy_grid_and_mixed_density_match():
    specs = [EnvSpec("mixed", "C", False, "occupancy"), EnvSpec("medium", "default", True, "occupancy"),
             EnvSpec("mixed", "default", False, "occupancy")]
    run_against_driving_env(specs, [31, 32, 33], steps=90, action_seed=2, reseed_every_episode=True)


def test_a_batch_must_share_one_observation_type():
    with pytest.raises(ValueError, match="observation"):
        BatchEnv(load_config(), [EnvSpec("low", "default", False), EnvSpec("low", "default", False, "occupancy")])


@pytest.mark.slow
@pytest.mark.parametrize("block", range(4))
def test_many_episodes_match(block):
    rewards = ("default", "A", "B", "C")
    specs = [EnvSpec(("low", "medium", "high", "mixed")[k % 4], rewards[(k + block) % 4], k % 2 == 0,
                     penalty=0.1 * (k % 3 == 0)) for k in range(8)]
    run_against_driving_env(specs, [200 + 10 * block + k for k in range(8)], steps=200, action_seed=block)


def test_py_sum_is_pythons_float_sum():
    """Python 3.12+ adds floats with Neumaier compensation: the rewards' `sum(...)` is not left to right."""
    from hgpu.sim import py_sum
    rng = np.random.default_rng(0)
    pool = np.concatenate([rng.standard_normal(200), rng.standard_normal(200) * 1e16, [0.0, -0.0, 1.0, -1.0, 0.1,
                           0.2, 0.3, 1e16, -1e16, 1e308, -1e308, np.inf, -np.inf]])
    rows = [rng.choice(pool, size=int(rng.integers(1, 7))) for _ in range(5000)]
    rows += [[0.6, -2.0 * 0.0, -0.2 * 0.10113714416191533, -0.05 * 0.0, -0.05 * 1.0], [-0.0], [-0.0, -0.0], [1e308, 1e308, -1e308]]
    for n in range(1, 7):
        block = [r for r in rows if len(r) == n]
        items = [torch.tensor([float(r[i]) for r in block], dtype=torch.float64) for i in range(n)]
        got = py_sum(items).tolist()
        want = [sum(float(v) for v in r) for r in block]
        same = [g == w or (math.isnan(g) and math.isnan(w)) for g, w in zip(got, want)]
        signs = [math.copysign(1, g) == math.copysign(1, w) for g, w in zip(got, want) if g == 0]
        assert all(same) and all(signs), (n, [(r, g, w) for r, g, w, s in zip(block, got, want, same) if not s][:3])


def test_py_sum_adds_left_to_right_before_python_3_12(monkeypatch):
    import functools
    import operator
    import hgpu.sim as sim
    monkeypatch.setattr(sim, "COMPENSATED_SUM", False)
    rows = [[1e16, 1.0, 1.0], [0.6, -0.0, -0.020227428832383066, -0.0, -0.05], [-0.0]]
    for row in rows:
        got = sim.py_sum([torch.tensor([v], dtype=torch.float64) for v in row]).item()
        want = functools.reduce(operator.add, row, 0)
        assert got == want and math.copysign(1, got) == math.copysign(1, want), (row, got, want)


UNSUPPORTED = [("base", "policy_frequency", 2), ("low", "duration", 10), ("high", "collision_reward", -2),
               ("base", "other_vehicles_type", "highway_env.vehicle.behavior.AggressiveVehicle"),
               ("base", "action", {"type": "DiscreteMetaAction", "target_speeds": [20, 30]}),
               ("base", "offroad_terminal", True), ("base", "neighbour_vehicles_connected_lanes", True),
               ("kinematics", "see_behind", True), ("kinematics", "clip", False),
               ("kinematics", "features_range", {"x": [-100, 100]}), ("kinematics", "order", "shuffled"),
               ("occupancy", "grid_step", [2, 2]), ("occupancy", "as_image", True),
               ("kinematics", "vehicles_count", 0), ("kinematics", "vehicles_count", 5.0),
               ("base", "controlled_vehicles", 2), ("base", "controlled_vehicles", -1),
               ("base", "action", {"type": "DiscreteMetaAction", "lateral": False}),
               ("base", "action", {"type": "DiscreteMetaAction", "target_speeds": [20, 25, 30]})]


@pytest.mark.parametrize("where, key, value", UNSUPPORTED)
def test_settings_the_batch_does_not_reproduce_are_refused(where, key, value):
    cfg = load_config()
    base, densities = dict(cfg.env_base), {k: dict(v) for k, v in cfg.densities.items()}
    observations = {k: dict(v) for k, v in cfg.observations.items()}
    (base if where == "base" else observations[where] if where in observations else densities[where])[key] = value
    cfg = dataclasses.replace(cfg, env_base=base, densities=densities, observations=observations)
    obs = where if where in observations else "kinematics"
    with pytest.raises(ValueError, match=key):
        BatchEnv(cfg, [EnvSpec("mixed", "default", False, obs)])


def test_the_projects_settings_are_accepted():
    cfg = load_config()
    for obs in cfg.observations:
        BatchEnv(cfg, [EnvSpec(d, "default", False, obs) for d in ("low", "medium", "high", "mixed")])


def changed_cfg(base=None, densities=None, observations=None):
    """The project's configuration with some settings changed; None as a value removes the setting."""
    cfg = load_config()
    parts = {"env_base": dict(cfg.env_base), "densities": {k: dict(v) for k, v in cfg.densities.items()},
             "observations": {k: dict(v) for k, v in cfg.observations.items()}}
    changes = [(parts["env_base"], key, value) for key, value in (base or {}).items()]
    changes += [(parts["densities"][lv], key, value) for (lv, key), value in (densities or {}).items()]
    changes += [(parts["observations"][ob], key, value) for (ob, key), value in (observations or {}).items()]
    for part, key, value in changes:
        if value is None:
            part.pop(key)
        else:
            part[key] = value
    return dataclasses.replace(cfg, **parts)


@pytest.mark.parametrize("key, value", [("initial_lane_id", 0), ("ego_spacing", 0.5),
                                        ("observation", {"type": "Kinematics", "vehicles_count": 3})])
def test_a_setting_of_some_density_levels_only_is_refused_for_mixed(key, value):
    """DrivingEnv merges each episode's level into the last config, so such a setting carries over episodes."""
    cfg = changed_cfg(densities={("low", key): value})
    with pytest.raises(ValueError, match=key):
        BatchEnv(cfg, [EnvSpec("mixed", "default", False)])


def test_a_per_level_setting_of_every_level_matches():
    cfg = changed_cfg(densities={("low", "initial_lane_id"): 0, ("medium", "initial_lane_id"): 1,
                                 ("high", "initial_lane_id"): 3})
    run_against_driving_env([EnvSpec("mixed", "default", False), EnvSpec("low", "C", True)], [14, 3], 90, 4,
                            cfg=cfg)


def test_lanes_and_vehicle_counts_from_the_levels_or_the_defaults_match():
    cfg = changed_cfg(base={"vehicles_count": 25, "lanes_count": None},
                      densities={(lv, k): v for lv in ("low", "medium", "high")
                                 for k, v in (("lanes_count", 5), ("vehicles_count", None))})
    run_against_driving_env([EnvSpec("mixed", "default", False), EnvSpec("high", "B", True)], [14, 5], 50, 2, cfg=cfg)


def test_more_observed_vehicles_than_on_the_road_are_padded_like_highway_v0():
    cfg = changed_cfg(observations={("kinematics", "vehicles_count"): 40})
    run_against_driving_env([EnvSpec("low", "default", False)], [6], 20, 3, cfg=cfg)


def test_observations_may_have_other_names():
    cfg = load_config()
    names = {"kinematics": "kin", "occupancy": "occ"}
    cfg = dataclasses.replace(cfg, observations={names.get(k, k): v for k, v in cfg.observations.items()})
    run_against_driving_env([EnvSpec("mixed", "default", False, "kin"), EnvSpec("low", "C", True, "kin")], [14, 3],
                            30, 4, cfg=cfg)


@pytest.mark.parametrize("key, value", [("lanes_count", 4.0), ("controlled_vehicles", 1.0)])
def test_settings_highway_v0_cannot_run_fail_as_in_highway_v0(key, value):
    cfg = changed_cfg(base={key: value})
    spec = EnvSpec("medium", "default", False)
    with pytest.raises(TypeError):
        make_env(spec, cfg).reset(seed=1)
    with pytest.raises(TypeError):
        BatchEnv(cfg, [spec]).reset([1])


def test_an_observation_of_the_ego_only_matches():
    cfg = changed_cfg(observations={("kinematics", "vehicles_count"): 1})
    run_against_driving_env([EnvSpec("low", "default", False), EnvSpec("mixed", "C", True)], [6, 14], 20, 3, cfg=cfg)


EVERY_LEVEL = ("low", "medium", "high")


@pytest.mark.parametrize("key, low, others, error", [("lanes_count", 4.0, 4.0, TypeError),
                                                     ("vehicles_density", 0, 1.0, ZeroDivisionError)])
def test_a_level_highway_v0_cannot_run_is_refused_before_any_reset(key, low, others, error):
    """In a mixed slot the original fails at the first reset that draws the level, possibly late in training."""
    cfg = changed_cfg(densities={(lv, key): low if lv == "low" else others for lv in EVERY_LEVEL})
    with pytest.raises(error):
        BatchEnv(cfg, [EnvSpec("mixed", "default", False)])


@pytest.mark.parametrize("base, densities, key", [
    ({"initial_lane_id": 7}, {("low", "initial_lane_id"): 0, ("medium", "initial_lane_id"): 0}, "initial_lane_id"),
    ({"vehicles_density": 0}, {("high", "vehicles_density"): None}, "vehicles_density"),
    ({"lanes_count": 0}, {("medium", "lanes_count"): 4}, "lanes_count")])
def test_a_value_a_mixed_slot_never_uses_is_refused_rather_than_failed_on(base, densities, key):
    """A mixed DrivingEnv starts from the medium level and carries a setting over into the levels that do not write
    it, so it never meets the base value here; highway-v0 runs these, and the batch refuses them."""
    cfg = changed_cfg(base=base, densities=densities)
    with pytest.raises(ValueError, match=f"src.train.*{key}"):
        BatchEnv(cfg, [EnvSpec("mixed", "default", False)])


def test_two_controlled_vehicles_in_some_level_are_refused_as_not_reproduced():
    """highway-v0 runs them; the batch does not reproduce them, so they belong to src.train."""
    cfg = changed_cfg(densities={(lv, "controlled_vehicles"): 2 if lv == "low" else 1 for lv in EVERY_LEVEL})
    with pytest.raises(ValueError, match="src.train.*controlled_vehicles"):
        BatchEnv(cfg, [EnvSpec("mixed", "default", False)])


@pytest.mark.parametrize("obs, key, value", [
    ("occupancy", "features", ["presence", "vx", "vy", "on_road"]), ("occupancy", "grid_step", [5, 5]),
    ("occupancy", "grid_size", [[-27.5, 27.5], [-27.5, 27.5]]),
    ("occupancy", "features_range", {"vx": [-80, 80], "vy": [-80, 80]}),
    ("kinematics", "features_range", {"x": [-200, 200], "y": [-16, 16], "vx": [-80, 80], "vy": [-80, 80]}),
    ("kinematics", "features", [])])
def test_observation_settings_written_out_with_highway_v0s_defaults_match(obs, key, value):
    cfg = changed_cfg(observations={(obs, key): value})
    run_against_driving_env([EnvSpec("medium", "default", False, obs), EnvSpec("mixed", "C", True, obs)],
                            [3, 14], 12, 2, cfg=cfg)


def with_reward(weights, normalize):
    cfg = load_config()
    return dataclasses.replace(cfg, rewards={**cfg.rewards, "R": RewardSpec("R", "weighted", weights, normalize)})


@pytest.mark.parametrize("weights", [{}, {"speed": 0.0}, {"speed": float("nan")}])
@pytest.mark.parametrize("normalize", ["scale", "affine01"])
def test_a_reward_that_divides_by_zero_fails_as_in_the_original(weights, normalize):
    cfg, spec = with_reward(weights, normalize), EnvSpec("medium", "R", False)
    env = make_env(spec, cfg)
    env.reset(seed=1)
    with pytest.raises(ZeroDivisionError):
        env.step(1)
    batch = BatchEnv(cfg, [spec])   # the original fails at the first step only: a run without steps finishes
    batch.reset([1])
    with pytest.raises(ZeroDivisionError):
        batch.step(torch.tensor([1]))


def test_a_reward_without_weights_matches():
    run_against_driving_env([EnvSpec("medium", "R", False), EnvSpec("low", "R", True)], [3, 4], 20, 1,
                            cfg=with_reward({}, "none"))


def test_a_negative_vehicle_count_matches():
    cfg = changed_cfg(densities={(lv, "vehicles_count"): -1 for lv in EVERY_LEVEL})
    run_against_driving_env([EnvSpec("medium", "default", False, "occupancy")], [3], 10, 1, cfg=cfg)


@pytest.mark.parametrize("action", [{"type": "DiscreteMetaAction", "longitudinal": True, "lateral": True},
                                    {"type": "DiscreteMetaAction", "target_speeds": None}])
def test_an_action_written_out_with_highway_v0s_defaults_matches(action):
    cfg = changed_cfg(base={"action": action})
    run_against_driving_env([EnvSpec("medium", "default", False), EnvSpec("mixed", "C", True)], [3, 14], 12, 2,
                            cfg=cfg)


def test_a_simulation_frequency_of_0_matches():
    """highway-env divides by the simulation frequency only inside its frame loop, which then runs no frame."""
    cfg = changed_cfg(base={"simulation_frequency": 0})
    run_against_driving_env([EnvSpec("medium", "default", False), EnvSpec("mixed", "C", True)], [3, 14], 6, 2,
                            cfg=cfg)


def test_an_observation_set_in_every_density_level_is_refused_for_what_it_does():
    cfg = changed_cfg(densities={(lv, "observation"): {"type": "Kinematics"} for lv in EVERY_LEVEL})
    (problem,) = [p for p in unsupported_settings(cfg, set(EVERY_LEVEL), "kinematics", mixed=True)
                  if p.startswith("observation")]
    assert "instead of the run's observation" in problem and "only" not in problem


@pytest.mark.parametrize("duration", [3.0000001, 10 ** 20])
def test_a_duration_float32_cannot_hold_matches(duration):
    """highway-env compares the time with the duration in Python: in double precision, or exactly for an int."""
    run_against_driving_env([EnvSpec("low", "default", False)], [3], 6, 0, cfg=changed_cfg(base={"duration": duration}))


@pytest.mark.parametrize("base", [{"collision_reward": False}, {"collision_reward": True},
                                  {"reward_speed_range": [False, 30]}, {"collision_reward": -10 ** 20},
                                  {"high_speed_reward": 10 ** 20}, {"reward_speed_range": [-10 ** 20, 30]},
                                  {"right_lane_reward": 10 ** 20, "normalize_reward": False}])
def test_reward_settings_torch_cannot_hold_as_scalars_match(base):
    """highway-env meets these numbers with Python or numpy floats, which convert any bool or int to a float."""
    run_against_driving_env([EnvSpec("medium", "default", False), EnvSpec("mixed", "C", True)], [3, 14], 6, 2,
                            cfg=changed_cfg(base=base))


@pytest.mark.parametrize("base", [{"high_speed_reward": "4e-1"}, {"collision_reward": "-1e0"},
                                  {"right_lane_reward": "1e-1"}])
def test_reward_settings_written_as_text_fail_as_in_the_original(base):
    """PyYAML reads 4e-1 as text; highway-env's `setting * term` then fails at the first step."""
    cfg, spec = changed_cfg(base={**base, "normalize_reward": False}), EnvSpec("medium", "default", False)
    env = make_env(spec, cfg)
    env.reset(seed=1)
    with pytest.raises(TypeError):
        env.step(1)
    batch = BatchEnv(cfg, [spec])
    batch.reset([1])
    with pytest.raises(TypeError):
        batch.step(torch.tensor([1]))


def test_a_shared_setting_of_another_type_in_some_level_is_refused():
    """Equal values of other types can add up differently: 2**53 + 1 plus 1, or plus 1.0."""
    cfg = changed_cfg(base={"high_speed_reward": 2 ** 53 + 1},
                      densities={("low", "right_lane_reward"): 1, ("high", "right_lane_reward"): 1.0})
    with pytest.raises(ValueError, match="right_lane_reward"):
        BatchEnv(cfg, [EnvSpec("low", "default", False), EnvSpec("high", "default", False)])


@pytest.mark.parametrize("value, error", [(["2e1", "3e1"], TypeError), ([20], IndexError)])
def test_a_speed_range_highway_v0_cannot_reset_with_fails_when_the_batch_is_built(value, error):
    """highway-v0's reset computes the reward terms for its info, so src.train fails before it writes anything."""
    cfg, spec = changed_cfg(base={"reward_speed_range": value}), EnvSpec("medium", "default", False)
    with pytest.raises(error):
        make_env(spec, cfg)
    with pytest.raises(error):
        BatchEnv(cfg, [spec])


NAN, INF = float("nan"), float("inf")


@pytest.mark.parametrize("obs, base, densities", [
    ("kinematics", {}, {(lv, "vehicles_density"): NAN for lv in EVERY_LEVEL}),
    ("occupancy", {}, {(lv, "vehicles_density"): NAN for lv in EVERY_LEVEL}),
    ("kinematics", {}, {(lv, "vehicles_density"): 1e-310 for lv in EVERY_LEVEL}),   # 1 / density overflows
    ("kinematics", {"ego_spacing": NAN}, {}), ("kinematics", {"ego_spacing": INF}, {}),
    ("kinematics", {"ego_spacing": -1}, {}),   # the ego starts before the road
    ("occupancy", {"ego_spacing": 1e17}, {})])   # finite, but far beyond the road the batch was verified on
def test_a_level_placing_vehicles_off_the_road_is_refused(obs, base, densities):
    """highway-v0 fails on NaN positions, at reset or at the first step; the batch would run them on."""
    cfg = changed_cfg(base=base, densities=densities)
    with pytest.raises(ValueError, match="src.train.*off the road"):
        BatchEnv(cfg, [EnvSpec("medium", "default", False, obs)])


@pytest.mark.parametrize("base, densities", [
    ({}, {("medium", "vehicles_count"): 45.0, ("high", "vehicles_density"): 0}),
    ({"reward_speed_range": ["2e1", "3e1"]}, {("high", "vehicles_density"): 0}),
    ({"reward_speed_range": [20]}, {(lv, "vehicles_count"): 45.0 for lv in EVERY_LEVEL})])   # the scene fails first
def test_a_mixed_slot_fails_first_as_its_medium_level_does(base, densities):
    """A mixed DrivingEnv is built on the medium level, whose reset also computes the speed reward term."""
    cfg, spec = changed_cfg(base=base, densities=densities), EnvSpec("mixed", "default", False)
    with pytest.raises(TypeError):
        make_env(spec, cfg)
    with pytest.raises(TypeError):
        BatchEnv(cfg, [spec])


@pytest.mark.parametrize("action", ["DiscreteMetaAction", []])
def test_an_action_that_is_not_a_mapping_is_refused(action):
    cfg = changed_cfg(densities={("low", "action"): action})
    with pytest.raises(ValueError, match="src.train.*action"):
        BatchEnv(cfg, [EnvSpec("low", "default", False)])
