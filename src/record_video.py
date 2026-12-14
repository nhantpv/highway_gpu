"""Replay one evaluated episode exactly (same policy, condition and seed), optionally writing it to MP4."""
import argparse
import shutil
from pathlib import Path
from typing import Sequence

import pandas as pd
import torch

from src.config import ProjectConfig, load_config
from src.envs.make_env import EnvSpec, make_env
from src.eval.evaluate import episode_row, rollout
from src.eval.subject import eval_path, load_policy


def video_name(subject: str, test_density: str, shield_test: bool, eval_seed: int) -> str:
    return f"{subject}__{test_density}__shield{int(shield_test)}__seed{eval_seed}.mp4"


def replay_episode(subject: str, scale: str, test_density: str, shield_test: bool, eval_seed: int,
                   cfg: ProjectConfig, results_root: Path, video_dir: Path | None = None) -> dict:
    torch.set_num_threads(1)
    policy, reward, obs = load_policy(subject, scale, cfg, Path(results_root))
    spec = EnvSpec(test_density, reward, shield_test, obs)
    name = video_name(subject, test_density, shield_test, eval_seed)
    tmp = None if video_dir is None else Path(video_dir) / f"_tmp_{Path(name).stem}"
    env = make_env(spec, cfg) if tmp is None else make_env(spec, cfg, render_mode="rgb_array", video_folder=tmp)
    records, env_return, infer_ms = rollout(env, policy, int(eval_seed))
    env.close()
    if tmp is not None:
        clips = sorted(tmp.glob("*.mp4"))
        if not clips:
            raise RuntimeError(f"no video was written to {tmp}")
        shutil.move(str(clips[0]), str(Path(video_dir) / name))
        shutil.rmtree(tmp)
    return episode_row(records, env_return, infer_ms, int(eval_seed), cfg)


def pick_episodes(evals: pd.DataFrame, test_density: str, shield_test: bool) -> dict:
    g = evals[(evals["test_density"] == test_density) & (evals["shield_test"] == shield_test)]
    crashes = sorted(int(s) for s in g.loc[g["crashed"].astype(bool), "eval_seed"])
    safe = g[~g["crashed"].astype(bool)]
    good = int(safe.loc[safe["progress"].idxmax(), "eval_seed"]) if not safe.empty else None
    return {"crashes": crashes, "good": good}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", required=True)
    parser.add_argument("--subject", required=True)
    parser.add_argument("--test-density", required=True, choices=["low", "medium", "high"])
    parser.add_argument("--shield", action="store_true")
    parser.add_argument("--seed-set", default="final")
    parser.add_argument("--out", default="videos")
    parser.add_argument("--config-dir", default="configs")
    parser.add_argument("--results", default="results")
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--eval-seed", type=int)
    which.add_argument("--crashes", action="store_true")
    which.add_argument("--good", action="store_true")
    args = parser.parse_args(argv)
    cfg, results = load_config(args.config_dir), Path(args.results)

    path = eval_path(results, args.scale, args.seed_set, args.subject)
    evals = pd.read_csv(path) if path.exists() else None
    if args.eval_seed is not None:
        seeds = [args.eval_seed]
    else:
        if evals is None:
            print(f"no evaluation file {path}: run scripts.evaluate_matrix first")
            return 1
        picked = pick_episodes(evals, args.test_density, args.shield)
        seeds = picked["crashes"] if args.crashes else ([picked["good"]] if picked["good"] is not None else [])
        if not seeds:
            print("no matching episode to record")
            return 0

    out = Path(args.out) / args.scale
    out.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        row = replay_episode(args.subject, args.scale, args.test_density, args.shield, seed, cfg, results, out)
        print(f"{video_name(args.subject, args.test_density, args.shield, seed)}: steps {row['steps']}, "
              f"crashed {row['crashed']}, last actions {row['last_actions']}")
        if evals is not None:
            ref = evals[(evals["test_density"] == args.test_density) & (evals["shield_test"] == args.shield)
                        & (evals["eval_seed"] == seed)]
            if not ref.empty and (int(ref.iloc[0]["steps"]) != row["steps"]
                                  or bool(ref.iloc[0]["crashed"]) != row["crashed"]):
                print(f"WARNING: replay of seed {seed} differs from the evaluation file {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
