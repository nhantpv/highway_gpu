"""Collect raw results into one row per run (and test condition) and summarize them per configuration."""
import dataclasses
import json
from pathlib import Path
from typing import Sequence

import pandas as pd

from src.config import ProjectConfig, RunSpec
from src.envs.record import ACTION_NAMES, SHIELD_REASONS
from src.eval.stats import summarize
from src.eval.subject import BASELINE_PREFIX
from src.train import is_done

CONFIG_KEYS = ["kind", "algo", "reward", "density", "shield_train", "variant", "obs"]
MAIN_REWARDS = ("default", "A", "B", "C")
RUN_FIELDS = [f.name for f in dataclasses.fields(RunSpec)]
GROUP = ["subject", "test_density", "shield_test"]
MEAN_COLUMNS = ["mean_speed", "progress", "min_ttc", "mean_front_gap", "lane_changes", "lane_reversals", "steps",
                "infer_ms", "return_train"] + [f"return_{r}" for r in MAIN_REWARDS]


def _identity(subject: str) -> dict:
    if subject.startswith(BASELINE_PREFIX):
        return {"kind": "baseline", "algo": subject[len(BASELINE_PREFIX):], "reward": "default", "density": "none",
                "shield_train": "none", "variant": "default", "obs": "kinematics", "seed": 0}
    return {"kind": "run", **dataclasses.asdict(RunSpec.from_run_id(subject))}


def load_eval(results_root: Path, scale: str, seed_set: str = "final") -> pd.DataFrame:
    folder = Path(results_root) / scale / "eval" / seed_set
    paths = sorted(p for p in folder.glob("*.csv") if p.with_suffix(".json").exists()) if folder.is_dir() else []
    frames = []
    for path in paths:
        df = pd.read_csv(path)
        for k, v in _identity(path.stem).items():
            df[k] = v
        frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _per_run_columns(cfg: ProjectConfig) -> list[str]:
    return (["subject", *CONFIG_KEYS, "seed", "test_density", "shield_test", "episodes", "crashes", "collision_rate"]
            + MEAN_COLUMNS + [f"near_rate_{t:g}" for t in cfg.thresholds] + ["intervention_rate"]
            + [f"int_rate_{r}" for r in SHIELD_REASONS] + [f"act_share_{a}" for a in ACTION_NAMES]
            + [f"rps_{r}" for r in MAIN_REWARDS])


def per_run(evals: pd.DataFrame, cfg: ProjectConfig) -> pd.DataFrame:
    """One row per (subject, test_density, shield_test); with no evaluations, an empty frame with these columns."""
    if evals.empty:
        return pd.DataFrame(columns=_per_run_columns(cfg))
    rows = []
    for (subject, density, shield), g in evals.groupby(GROUP, sort=True):
        steps = float(g["steps"].sum())
        row = {"subject": subject, **{k: g[k].iloc[0] for k in CONFIG_KEYS}, "seed": g["seed"].iloc[0],
               "test_density": density, "shield_test": bool(shield), "episodes": len(g),
               "crashes": int(g["crashed"].sum()), "collision_rate": float(g["crashed"].mean())}
        row.update({c: float(g[c].mean()) for c in MEAN_COLUMNS})
        row.update({f"near_rate_{t:g}": 100.0 * float(g[f"near_{t:g}"].sum()) / steps for t in cfg.thresholds})
        row["intervention_rate"] = 100.0 * float(g["interventions"].sum()) / steps
        row.update({f"int_rate_{r}": 100.0 * float(g[f"int_{r}"].sum()) / steps for r in SHIELD_REASONS})
        row.update({f"act_share_{a}": float(g[f"act_{a}"].sum()) / steps for a in ACTION_NAMES})
        row.update({f"rps_{r}": float(g[f"return_{r}"].sum()) / steps for r in MAIN_REWARDS})
        rows.append(row)
    return pd.DataFrame(rows, columns=_per_run_columns(cfg))


def main_runs(runs: pd.DataFrame) -> pd.DataFrame:
    keep = ((runs["kind"] == "run") & (runs["density"] == "medium") & (runs["shield_train"] == "none")
            & (runs["variant"] == "default") & (runs["obs"] == "kinematics"))
    return runs[keep]


def summarize_configs(runs: pd.DataFrame, metric: str, by: Sequence[str]) -> pd.DataFrame:
    by = list(by)
    rows = [{**dict(zip(by, key if isinstance(key, tuple) else (key,))), **summarize(g[metric].to_numpy())}
            for key, g in runs.groupby(by, sort=True)]
    return pd.DataFrame(rows, columns=by + ["n", "mean", "std", "iqm", "ci_low", "ci_high"])


def _done_runs(results_root: Path, scale: str) -> list[Path]:
    folder = Path(results_root) / scale / "runs"
    return sorted(d for d in folder.iterdir() if is_done(d)) if folder.is_dir() else []


def _run_columns(d: Path) -> dict:
    return {"subject": d.name, **dataclasses.asdict(RunSpec.from_run_id(d.name))}


def load_run_meta(results_root: Path, scale: str) -> pd.DataFrame:
    rows = []
    for d in _done_runs(results_root, scale):
        config = json.loads((d / "config.json").read_text(encoding="utf-8"))
        timing = json.loads((d / "timing.json").read_text(encoding="utf-8"))
        rows.append({**_run_columns(d), "total_steps": config["total_steps"], "git_commit": config["git_commit"],
                     "git_dirty": config["git_dirty"], "train_seconds": timing["train_seconds"],
                     "eval_seconds": timing["eval_seconds"], "steps_per_second": timing["steps_per_second"]})
    return pd.DataFrame(rows, columns=["subject", *RUN_FIELDS, "total_steps", "git_commit", "git_dirty",
                                       "train_seconds", "eval_seconds", "steps_per_second"])


def _load_run_csv(results_root: Path, scale: str, name: str) -> pd.DataFrame:
    frames = []
    for d in _done_runs(results_root, scale):
        df = pd.read_csv(d / name)
        for k, v in _run_columns(d).items():
            df[k] = v
        frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def load_curves(results_root: Path, scale: str) -> pd.DataFrame:
    return _load_run_csv(results_root, scale, "curve.csv")


def load_train_episodes(results_root: Path, scale: str) -> pd.DataFrame:
    return _load_run_csv(results_root, scale, "train_episodes.csv")


def _commit(meta: dict) -> str:
    return meta["git_commit"] + ("+dirty" if meta["git_dirty"] else "")


def commit_sets(results_root: Path, scale: str, seed_set: str = "final") -> dict[str, list[str]]:
    train = {_commit(json.loads((d / "config.json").read_text(encoding="utf-8")))
             for d in _done_runs(results_root, scale)}
    folder = Path(results_root) / scale / "eval" / seed_set
    evals = {_commit(json.loads(p.read_text(encoding="utf-8"))) for p in folder.glob("*.json")} \
        if folder.is_dir() else set()
    return {"train": sorted(train), "eval": sorted(evals)}
