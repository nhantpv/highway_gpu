"""The lockstep trainer writes each run's folder as src/train.py does, and continues exactly after a stop."""
import copy
import dataclasses
import json
import pathlib
import shutil

import pandas as pd
import pytest
import torch

import hgpu.train as htrain
from hgpu.agents import BatchDDQN
from hgpu.train import GroupTrainer, make_groups
from src.config import RunSpec, Scale, load_config
from src.train import config_matches, is_done, run_dir, train_run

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
    monkeypatch.setattr(htrain, "CODE_HASH", "other code")
    with pytest.raises(ValueError, match="code"):
        GroupTrainer(group, "tiny", cfg, tmp_path).run()


def test_progress_of_another_group_is_never_dropped(tmp_path):
    cfg = tiny_cfg()
    assert not GroupTrainer(RUNS[:2], "tiny", cfg, tmp_path).run(until_step=20)
    with pytest.raises(ValueError, match="another group"):
        GroupTrainer(RUNS[:1], "tiny", cfg, tmp_path).run()


SEEDS = [RunSpec("ddqn", "C", "medium", "shield", "default", "kinematics", s) for s in (0, 1)]


@pytest.mark.parametrize("algo", ["ddqn", "ppo"])
def test_loading_a_checkpoint_keeps_cpu_state_on_the_cpu(tmp_path, algo):
    """On a GPU, the random generators and diagnostics kept on the CPU must stay there: the meta device stands
    in for the GPU."""
    cfg = tiny_cfg(learning_starts=10, n_steps=16)
    run = RunSpec(algo, "C", "medium", "shield", "default", "kinematics", 0)
    assert not GroupTrainer([run], "tiny", cfg, tmp_path).run(until_step=40)
    trainer = GroupTrainer([run], "tiny", cfg, tmp_path)
    trainer.device = torch.device("meta")
    trainer._resume_problem = lambda payload: None
    payload = trainer._load()
    assert payload["rng"]["torch"].device.type == "cpu"
    assert payload["diag_sums"] and all(v.device.type == "cpu" for v in payload["diag_sums"].values())


def test_a_checkpoint_records_the_code_the_process_loaded(tmp_path, monkeypatch):
    cfg = tiny_cfg()
    loaded = htrain.CODE_HASH   # hashed when the module was imported
    trainer = GroupTrainer(SEEDS[:1], "tiny", cfg, tmp_path)
    monkeypatch.setattr(htrain, "code_hash", lambda: "edited on disk while training")
    assert not trainer.run(until_step=20)
    assert torch.load(trainer.ckpt, weights_only=False)["code_hash"] == loaded


def test_a_group_continues_whatever_order_its_runs_come_in(tmp_path):
    cfg = tiny_cfg(learning_starts=10)
    assert GroupTrainer(SEEDS, "tiny", cfg, tmp_path / "whole").run()
    assert not GroupTrainer(SEEDS, "tiny", cfg, tmp_path / "stopped").run(until_step=60)
    assert GroupTrainer(SEEDS[::-1], "tiny", cfg, tmp_path / "stopped").run()
    for run in SEEDS:
        assert_same_outputs(outputs(tmp_path / "whole", run), outputs(tmp_path / "stopped", run))


@pytest.mark.parametrize("fail_at", ["model", "done"])
def test_an_interrupted_finish_is_completed_by_the_same_command(tmp_path, monkeypatch, fail_at):
    cfg = tiny_cfg(learning_starts=10)
    assert GroupTrainer(SEEDS, "tiny", cfg, tmp_path / "whole").run()
    root = tmp_path / "stopped"
    assert not GroupTrainer(SEEDS, "tiny", cfg, root).run(until_step=60)
    second = run_dir(root, "tiny", SEEDS[1].run_id)
    with monkeypatch.context() as m:
        if fail_at == "model":
            save_run = BatchDDQN.save_run
            m.setattr(BatchDDQN, "save_run",
                      lambda self, r, f: (_ for _ in ()).throw(OSError("disk full")) if r == 1 else save_run(self, r, f))
        else:
            write_text = pathlib.Path.write_text
            m.setattr(pathlib.Path, "write_text", lambda self, *a, **k: (_ for _ in ()).throw(OSError("disk full"))
                      if self == second / "DONE" else write_text(self, *a, **k))
        with pytest.raises(OSError):
            GroupTrainer(SEEDS, "tiny", cfg, root).run()
    for group in htrain.plan_groups(SEEDS, "tiny", cfg, root, max_runs=64):
        assert GroupTrainer(group, "tiny", cfg, root).run()
    for run in SEEDS:
        assert is_done(run_dir(root, "tiny", run.run_id))
        assert_same_outputs(outputs(tmp_path / "whole", run), outputs(root, run))
    assert not list((root / "tiny" / htrain.GROUPS).iterdir())


def test_a_marked_finish_is_completed_whatever_the_command_asks(tmp_path, monkeypatch):
    cfg = tiny_cfg(learning_starts=10)
    second = run_dir(tmp_path, "tiny", SEEDS[1].run_id)
    with monkeypatch.context() as m:
        write_text = pathlib.Path.write_text
        m.setattr(pathlib.Path, "write_text", lambda self, *a, **k: (_ for _ in ()).throw(OSError("disk full"))
                  if self == second / "DONE" else write_text(self, *a, **k))
        with pytest.raises(OSError):
            GroupTrainer(SEEDS, "tiny", cfg, tmp_path).run()
    assert htrain.plan_groups(SEEDS[1:], "tiny", cfg, tmp_path, max_runs=64) == []
    assert is_done(second)
    assert not list((tmp_path / "tiny" / htrain.GROUPS).iterdir())


def test_an_unreadable_group_file_is_named(tmp_path):
    groups = tmp_path / "tiny" / htrain.GROUPS
    groups.mkdir(parents=True)
    (groups / "0123456789ab.json").write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="0123456789ab.json"):
        htrain.plan_groups(SEEDS, "tiny", tiny_cfg(), tmp_path, max_runs=64)


def test_run_config_records_the_commit_the_process_loaded(tmp_path, monkeypatch):
    loaded = htrain.CODE_VERSION
    monkeypatch.setattr(htrain, "code_version", lambda: {"commit": "edited while training", "dirty": True})
    assert not GroupTrainer(SEEDS[:1], "tiny", tiny_cfg(), tmp_path).run(until_step=5)
    config = json.loads((run_dir(tmp_path, "tiny", SEEDS[0].run_id) / "config.json").read_text(encoding="utf-8"))
    assert (config["git_commit"], config["git_dirty"]) == (loaded["commit"], loaded["dirty"])


def test_a_missing_run_folder_of_an_unfinished_group_is_named(tmp_path):
    cfg = tiny_cfg()
    assert not GroupTrainer(SEEDS, "tiny", cfg, tmp_path).run(until_step=5)
    shutil.rmtree(run_dir(tmp_path, "tiny", SEEDS[1].run_id))
    with pytest.raises(ValueError, match=SEEDS[1].run_id):
        GroupTrainer(SEEDS, "tiny", cfg, tmp_path).run()


def test_a_run_folder_deleted_after_a_marked_finish_is_trained_again(tmp_path, monkeypatch):
    """Like src.train, where a deleted run folder means the run is trained again."""
    cfg = tiny_cfg(learning_starts=10)
    first, second = (run_dir(tmp_path, "tiny", r.run_id) for r in SEEDS)
    with monkeypatch.context() as m:
        write_text = pathlib.Path.write_text
        m.setattr(pathlib.Path, "write_text", lambda self, *a, **k: (_ for _ in ()).throw(OSError("disk full"))
                  if self == first / "DONE" else write_text(self, *a, **k))
        with pytest.raises(OSError):
            GroupTrainer(SEEDS, "tiny", cfg, tmp_path).run()
    shutil.rmtree(second)
    assert htrain.plan_groups(SEEDS, "tiny", cfg, tmp_path, max_runs=64) == [[SEEDS[1]]]
    assert is_done(first)
    assert not list((tmp_path / "tiny" / htrain.GROUPS).iterdir())


def test_a_fractional_duration_trains_as_the_original(tmp_path):
    cfg = tiny_cfg()
    cfg = dataclasses.replace(cfg, env_base={**cfg.env_base, "duration": 12.5})
    run = RUNS[0]
    train_all([run], cfg, tmp_path / "hgpu")
    train_run(run, "tiny", cfg, tmp_path / "orig")
    assert_same_outputs(outputs(tmp_path / "hgpu", run), outputs(tmp_path / "orig", run))


def test_an_emptied_run_folder_of_an_unfinished_group_is_named(tmp_path):
    cfg = tiny_cfg()
    assert not GroupTrainer(SEEDS, "tiny", cfg, tmp_path).run(until_step=5)
    second = run_dir(tmp_path, "tiny", SEEDS[1].run_id)
    shutil.rmtree(second)
    second.mkdir()
    with pytest.raises(ValueError, match=SEEDS[1].run_id):
        GroupTrainer(SEEDS, "tiny", cfg, tmp_path).run()


def test_a_run_deleted_after_a_marked_finish_is_not_reported_finished(tmp_path, monkeypatch):
    cfg = tiny_cfg(learning_starts=10)
    first, second = (run_dir(tmp_path, "tiny", r.run_id) for r in SEEDS)
    with monkeypatch.context() as m:
        write_text = pathlib.Path.write_text
        m.setattr(pathlib.Path, "write_text", lambda self, *a, **k: (_ for _ in ()).throw(OSError("disk full"))
                  if self == first / "DONE" else write_text(self, *a, **k))
        with pytest.raises(OSError):
            GroupTrainer(SEEDS, "tiny", cfg, tmp_path).run()
    shutil.rmtree(second)
    with pytest.raises(ValueError, match=SEEDS[1].run_id):
        GroupTrainer(SEEDS, "tiny", cfg, tmp_path).run()
    assert is_done(first)


def test_the_timing_runs_skipped_are_those_of_the_algorithm_asked(tmp_path, capsys):
    assert htrain.main(["--scale", "full", "--exp", "TIMING", "--algo", "ppo", "--results", str(tmp_path)]) == 0
    assert "skipping 1 TIMING runs" in capsys.readouterr().out


def test_a_group_the_batch_refuses_writes_nothing(tmp_path):
    """Otherwise its group file, found unfinished, would be tried first by every later command."""
    cfg = tiny_cfg()
    cfg = dataclasses.replace(cfg, env_base={**cfg.env_base, "policy_frequency": 2})
    with pytest.raises(ValueError, match="src.train.*policy_frequency"):
        GroupTrainer(RUNS[:1], "tiny", cfg, tmp_path).run()
    assert [p for p in tmp_path.rglob("*") if p.is_file()] == []
    assert not run_dir(tmp_path, "tiny", RUNS[0].run_id).exists()
