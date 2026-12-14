"""Final evaluation of one subject (a trained run or a baseline) at every test density, with and without shield."""
import argparse
import dataclasses
import hashlib
import json
from pathlib import Path
from typing import Sequence

import pandas as pd
import torch

from src.agents.baselines import BASELINES, Policy, make_baseline
from src.config import ProjectConfig, RunSpec, load_config
from src.envs.make_env import EnvSpec, make_env
from src.eval.evaluate import SCORING_REWARDS, evaluate
from src.provenance import git_state, library_versions
from src.train import is_done, make_agent, run_dir

BASELINE_PREFIX = "baseline__"
TEST_DENSITIES = ("low", "medium", "high")


def baseline_subjects() -> list[str]:
    return [BASELINE_PREFIX + name for name in BASELINES]


def eval_path(results_root: Path, scale: str, seed_set: str, subject: str) -> Path:
    return Path(results_root) / scale / "eval" / seed_set / f"{subject}.csv"


def load_policy(subject: str, scale: str, cfg: ProjectConfig, results_root: Path,
                model: Path | None = None) -> tuple[Policy, str, str]:
    """Return (policy, reward name, observation name) for a baseline or a finished run (its model.pt by default)."""
    if subject.startswith(BASELINE_PREFIX):
        return make_baseline(subject[len(BASELINE_PREFIX):], cfg, seed=0), "default", "kinematics"
    run = RunSpec.from_run_id(subject)
    d = run_dir(results_root, scale, subject)
    if not is_done(d):
        raise FileNotFoundError(f"run {subject} has not finished training in {d}")
    stored = json.loads((d / "config.json").read_text(encoding="utf-8"))
    env = make_env(EnvSpec("medium", "default", False, run.obs), cfg)
    obs_dim, n_actions = env.observation_space.shape[0], env.action_space.n
    env.close()
    agent = make_agent(run.algo, obs_dim, n_actions, stored["algo_params"], stored["total_steps"], run.seed)
    agent.load(d / "model.pt" if model is None else model)
    return (lambda obs, _env: agent.greedy(obs)), run.reward, run.obs


def curve_levels(cfg: ProjectConfig, scale: str) -> dict[str, float]:
    """T3's common levels: mean return_default of the TTC-rule and idle baselines scored like one learning-curve point
    (the `curve` seeds, curve_episodes episodes, medium density, no shield)."""
    seeds = cfg.eval_seeds("curve", cfg.scales[scale].curve_episodes)
    spec = EnvSpec("medium", "default", False, "kinematics")
    return {name: float(evaluate(make_baseline(name, cfg, seed=0), spec, cfg, seeds)["return_default"].mean())
            for name in ("ttc_rule", "idle")}


def eval_fingerprint(subject: str, scale: str, cfg: ProjectConfig, results_root: Path) -> dict:
    """What an evaluation depends on besides the code: the model file and every configuration value it reads."""
    if subject.startswith(BASELINE_PREFIX):
        reward, obs, model = "default", "kinematics", None
    else:
        run = RunSpec.from_run_id(subject)
        reward, obs = run.reward, run.obs
        model_path = run_dir(results_root, scale, subject) / "model.pt"
        model = hashlib.sha256(model_path.read_bytes()).hexdigest() if model_path.exists() else None
    fingerprint = {"model": model, "n_episodes": cfg.scales[scale].eval_episodes,
                   "env": {d: cfg.env_config(d, obs) for d in TEST_DENSITIES},
                   "rewards": {r: dataclasses.asdict(cfg.rewards[r]) for r in sorted({*SCORING_REWARDS, reward})},
                   "shield": dataclasses.asdict(cfg.shield), "thresholds": list(cfg.thresholds)}
    return json.loads(json.dumps(fingerprint))


def stale_evaluations(scale: str, seed_set: str, cfg: ProjectConfig, results_root: Path) -> list[str]:
    """Finished evaluations whose run is gone, or whose model or configuration differs from the current one."""
    folder = Path(results_root) / scale / "eval" / seed_set
    stale = []
    for meta_path in sorted(folder.glob("*.json")) if folder.is_dir() else []:
        subject = meta_path.stem
        if not subject.startswith(BASELINE_PREFIX) and not is_done(run_dir(results_root, scale, subject)):
            stale.append(subject)
        elif json.loads(meta_path.read_text(encoding="utf-8")).get("fingerprint") != \
                eval_fingerprint(subject, scale, cfg, results_root):
            stale.append(subject)
    return stale


def evaluate_subject(subject: str, scale: str, seed_set: str, cfg: ProjectConfig,
                     results_root: Path = Path("results")) -> Path:
    path = eval_path(results_root, scale, seed_set, subject)
    meta_path = path.with_suffix(".json")
    if meta_path.exists():
        return path
    torch.set_num_threads(1)
    fingerprint = eval_fingerprint(subject, scale, cfg, results_root)
    policy, reward, obs = load_policy(subject, scale, cfg, results_root)
    n = cfg.scales[scale].eval_episodes
    seeds = cfg.eval_seeds(seed_set, n)
    frames = []
    for density in TEST_DENSITIES:
        for shield in (False, True):
            df = evaluate(policy, EnvSpec(density, reward, shield, obs), cfg, seeds)
            df.insert(0, "shield_test", shield)
            df.insert(0, "test_density", density)
            df.insert(0, "subject", subject)
            frames.append(df)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(frames, ignore_index=True).to_csv(path, index=False)
    state = git_state()
    meta = {"subject": subject, "seed_set": seed_set, "n_episodes": n, "git_commit": state["commit"],
            "git_dirty": state["dirty"], "versions": library_versions(), "fingerprint": fingerprint}
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate one subject.")
    parser.add_argument("--scale", required=True)
    parser.add_argument("--subject", required=True)
    parser.add_argument("--seed-set", default="final", choices=["final", "select", "calib"])
    parser.add_argument("--config-dir", default="configs")
    parser.add_argument("--results", default="results")
    args = parser.parse_args(argv)
    evaluate_subject(args.subject, args.scale, args.seed_set, load_config(args.config_dir), Path(args.results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
