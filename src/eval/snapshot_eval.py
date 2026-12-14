"""Evaluate the weights a run saved at one step (a snapshot, or the final model) at one density, without shield."""
import argparse
import hashlib
import json
from pathlib import Path
from typing import Sequence

import torch

from src.config import ProjectConfig, load_config
from src.envs.make_env import EnvSpec
from src.eval.evaluate import evaluate
from src.eval.subject import load_policy
from src.provenance import git_state, library_versions
from src.train import run_dir, snapshot_path


def snapshot_eval_path(results_root: Path, scale: str, seed_set: str, density: str, run_id: str, step: int) -> Path:
    return Path(results_root) / scale / "eval_snapshots" / seed_set / density / f"{run_id}__step{step}.csv"


def weights_file(results_root: Path, scale: str, run_id: str, step: int) -> Path:
    """The run's final model at its last step, otherwise its snapshot at `step`."""
    d = run_dir(results_root, scale, run_id)
    total = json.loads((d / "config.json").read_text(encoding="utf-8"))["total_steps"]
    return d / "model.pt" if step == total else snapshot_path(d, step)


def _sha256(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def snapshot_eval_status(run_id: str, step: int, scale: str, seed_set: str, density: str, n_episodes: int,
                         results_root: Path = Path("results")) -> str:
    """"missing", "done", or "stale" when the stored evaluation used other weights or another episode count."""
    meta_path = snapshot_eval_path(results_root, scale, seed_set, density, run_id, step).with_suffix(".json")
    if not meta_path.exists():
        return "missing"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    same = (meta["n_episodes"] == n_episodes
            and meta["model_sha256"] == _sha256(weights_file(results_root, scale, run_id, step)))
    return "done" if same else "stale"


def evaluate_snapshot(run_id: str, step: int, scale: str, seed_set: str, density: str, n_episodes: int,
                      cfg: ProjectConfig, results_root: Path = Path("results")) -> Path:
    """Score the weights of `run_id` at `step` on `n_episodes` seeds of `seed_set`; a finished evaluation is kept."""
    path = snapshot_eval_path(results_root, scale, seed_set, density, run_id, step)
    status = snapshot_eval_status(run_id, step, scale, seed_set, density, n_episodes, results_root)
    if status == "done":
        return path
    if status == "stale":
        raise ValueError(f"{path} is stale: it was made with other weights or another episode count; move it and "
                         f"its .json away to evaluate again")
    torch.set_num_threads(1)
    d = run_dir(results_root, scale, run_id)
    model = weights_file(results_root, scale, run_id, step)
    if not model.exists():
        raise FileNotFoundError(f"{run_id} has no weights for step {step}: {model} does not exist")
    policy, reward, obs = load_policy(run_id, scale, cfg, results_root, model=model)
    df = evaluate(policy, EnvSpec(density, reward, False, obs), cfg, cfg.eval_seeds(seed_set, n_episodes))
    df.insert(0, "shield_test", False)
    df.insert(0, "test_density", density)
    df.insert(0, "step", step)
    df.insert(0, "subject", run_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    state = git_state()
    meta = {"subject": run_id, "step": step, "model": model.relative_to(d).as_posix(),
            "model_sha256": _sha256(model), "seed_set": seed_set,
            "test_density": density, "shield_test": False, "n_episodes": n_episodes, "git_commit": state["commit"],
            "git_dirty": state["dirty"], "versions": library_versions()}
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate one run's weights at one step.")
    parser.add_argument("--scale", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--seed-set", default="calib", choices=["final", "select", "calib"])
    parser.add_argument("--density", default="medium", choices=["low", "medium", "high"])
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--config-dir", default="configs")
    parser.add_argument("--results", default="results")
    args = parser.parse_args(argv)
    evaluate_snapshot(args.run_id, args.step, args.scale, args.seed_set, args.density, args.episodes,
                      load_config(args.config_dir), Path(args.results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
