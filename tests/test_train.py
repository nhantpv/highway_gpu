"""The lockstep trainer writes each run's folder as src/train.py does, and continues exactly after a stop."""
import copy
import dataclasses
import json

import pandas as pd
import pytest
import torch

import hgpu.train as htrain
from hgpu.train import GroupTrainer, make_groups
from src.config import RunSpec, Scale, load_config
from src.train import config_matches, run_dir, train_run

TOTAL = 100


def tiny_cfg(learning_starts=10_000, n_steps=10_000):
    cfg = load_config()
    algos = copy.deepcopy(cfg.algos)
    algos["ddqn"]["default"].update(hidden=[32, 32], learning_starts=learning_starts, buffer_size=400,
                                    batch_size=16, target_update=30, eps_decay_steps=60)
    algos["ppo"]["default"].update(hidden=[32, 32], n_steps=n_steps, minibatch_size=16, n_epochs=2)
    scales = {**cfg.scales, "tiny": Scale("tiny", TOTAL, (0, 1), (0,), 2, 2, 2, (50,))}
    return dataclasses.replace(cfg, algos=algos, scales=scales)


def outputs(root, run):
    d = run_dir(root, "tiny", run.run_id)
    curve = pd.read_csv(d / "curve.csv")
    curve = curve.drop(columns=[c for c in curve.columns if c == "infer_ms"])
    return {"episodes": pd.read_csv(d / "train_episodes.csv"), "curve": curve,
            "model": torch.load(d / "model.pt", weights_only=True),
            "snapshot": torch.load(d / "snapshots" / "step_50.pt", weights_only=True), "dir": d}


def assert_same_outputs(a, b, diag=True):
    pd.testing.assert_frame_equal(a["episodes"], b["episodes"], check_exact=True)
    curve_a, curve_b = a["curve"], b["curve"]
    if not diag:
        curve_a = curve_a[[c for c in curve_a.columns if not c.startswith("diag_")]]
        curve_b = curve_b[[c for c in curve_b.columns if not c.startswith("diag_")]]
    pd.testing.assert_frame_equal(curve_a, curve_b, check_exact=True)
    for key in ("model", "snapshot"):
        for net, state in a[key].items():
            for name, value in state.items():
                assert torch.equal(value, b[key][net][name]), (key, net, name)


RUNS = [RunSpec("ddqn", "C", "medium", "shield", "default", "kinematics", 0),
        RunSpec("ddqn", "A", "mixed", "none", "default", "kinematics", 1),
        RunSpec("ppo", "B", "high", "shield_pen", "default", "kinematics", 2),
        RunSpec("ddqn", "C", "low", "none", "default", "occupancy", 3)]


def train_all(runs, cfg, root, **kw):
    for group in make_groups(runs, cfg, max_runs=64):
        assert GroupTrainer(group, "tiny", cfg, root).run(**kw)


def test_without_learning_the_runs_are_the_original_runs(tmp_path):
    """No update happens (learning_starts and n_steps beyond the budget): the networks keep the original initial
    weights, so every training episode, curve point, snapshot and model must be the original's, bit for bit."""
    cfg = tiny_cfg()
    train_all(RUNS, cfg, tmp_path / "hgpu")
    for run in RUNS:
        train_run(run, "tiny", cfg, tmp_path / "orig")
        mine, orig = outputs(tmp_path / "hgpu", run), outputs(tmp_path / "orig", run)
        assert_same_outputs(mine, orig)
        assert config_matches(mine["dir"], run, "tiny", cfg)
        stored = json.loads((mine["dir"] / "config.json").read_text(encoding="utf-8"))
        original = json.loads((orig["dir"] / "config.json").read_text(encoding="utf-8"))
        assert set(original) <= set(stored) and stored["trainer"]["name"] == "hgpu"
        assert (mine["dir"] / "DONE").exists() and (mine["dir"] / "timing.json").exists()


LEARNING = [RunSpec("ddqn", "C", "medium", "shield", "default", "kinematics", 0),
            RunSpec("ddqn", "B", "high", "none", "lr1e-3", "kinematics", 1),
            RunSpec("ppo", "C", "mixed", "shield_pen", "default", "kinematics", 2),
            RunSpec("ppo", "default", "medium", "none", "gamma0.8", "kinematics", 3)]


def test_a_stopped_group_continues_exactly(tmp_path):
    cfg = tiny_cfg(learning_starts=10, n_steps=32)
    train_all(LEARNING, cfg, tmp_path / "straight")
    for group in make_groups(LEARNING, cfg, max_runs=64):
        assert not GroupTrainer(group, "tiny", cfg, tmp_path / "stopped").run(until_step=37)
        assert not GroupTrainer(group, "tiny", cfg, tmp_path / "stopped").run(until_step=61)
        assert GroupTrainer(group, "tiny", cfg, tmp_path / "stopped").run()
    for run in LEARNING:
        a, b = outputs(tmp_path / "straight", run), outputs(tmp_path / "stopped", run)
        assert_same_outputs(a, b)
        assert "diag_loss" in a["curve"] or "diag_value_loss" in a["curve"]
        assert json.loads((b["dir"] / "timing.json").read_text(encoding="utf-8"))["resumes"] == 2


def test_runs_are_grouped_by_what_a_batch_must_share():
    cfg = tiny_cfg()
    runs = [RunSpec("ddqn", "default", "medium", "none", "default", "kinematics", 0),
            RunSpec("ddqn", "C", "mixed", "shield", "lr1e-3", "kinematics", 1),
            RunSpec("ddqn", "C", "medium", "none", "default", "occupancy", 0),
            RunSpec("ppo", "default", "medium", "none", "default", "kinematics", 0),
            RunSpec("ppo", "default", "medium", "none", "cand1", "kinematics", 0)]
    groups = [{r.run_id for r in g} for g in make_groups(runs, cfg, max_runs=64)]
    assert sorted(map(len, groups)) == [1, 1, 1, 2]
    assert {runs[0].run_id, runs[1].run_id} in groups
    assert len(make_groups(runs, cfg, max_runs=1)) == 5


def test_timing_runs_are_refused():
    with pytest.raises(ValueError, match="timing"):
        make_groups([RunSpec("ddqn", "default", "medium", "none", "timing", "kinematics", 0)], tiny_cfg(), 64)


def test_a_checkpoint_from_other_code_is_not_resumed(tmp_path, monkeypatch):
    cfg = tiny_cfg(learning_starts=10)
    group = RUNS[:2]
    assert not GroupTrainer(group, "tiny", cfg, tmp_path).run(until_step=20)
    monkeypatch.setattr(htrain, "code_hash", lambda: "other code")
    with pytest.raises(ValueError, match="code"):
        GroupTrainer(group, "tiny", cfg, tmp_path).run()


def test_progress_of_another_group_is_never_dropped(tmp_path):
    cfg = tiny_cfg()
    assert not GroupTrainer(RUNS[:2], "tiny", cfg, tmp_path).run(until_step=20)
    with pytest.raises(ValueError, match="another group"):
        GroupTrainer(RUNS[:1], "tiny", cfg, tmp_path).run()
