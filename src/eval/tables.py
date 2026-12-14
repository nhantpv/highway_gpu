"""Tables T0-T6. T0's headline configurations are chosen on the held-out `select` seed set."""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import ProjectConfig
from src.envs.rewards import sanity_row
from src.eval.aggregate import MAIN_REWARDS, main_runs
from src.eval.stats import iqm, summarize, wilson_interval

DENSITIES = ("low", "medium", "high")
LABELS = {"ddqn": "Double DQN", "ppo": "PPO"}


def pct_change(value: float, baseline: float) -> float:
    if baseline == 0 or math.isnan(baseline):
        return float("nan")
    return 100.0 * (value - baseline) / baseline


def _near(cfg: ProjectConfig) -> str:
    return f"near_rate_{cfg.ttc_threshold:g}"


def _main(runs: pd.DataFrame) -> pd.DataFrame:
    if runs.empty:
        return runs
    m = main_runs(runs)
    return m[m["reward"].isin(MAIN_REWARDS)]


def _at(runs: pd.DataFrame, density: str, shield: bool) -> pd.DataFrame:
    return runs[(runs["test_density"] == density) & (runs["shield_test"] == shield)]


def _baseline(runs: pd.DataFrame, name: str) -> pd.DataFrame:
    return runs[(runs["kind"] == "baseline") & (runs["algo"] == name)]


def best_configs(select_runs: pd.DataFrame, cfg: ProjectConfig) -> pd.DataFrame:
    cols = ["algo", "shield_test", "reward"]
    if select_runs.empty:
        return pd.DataFrame(columns=cols)
    rule = _at(_baseline(select_runs, "ttc_rule"), "medium", False)
    floor = float(rule["mean_speed"].mean()) if not rule.empty else -np.inf
    m = _main(select_runs)
    m = m[m["test_density"] == "medium"]
    rows = []
    for (algo, shield), g in m.groupby(["algo", "shield_test"], sort=True):
        t = g.groupby("reward").agg(speed=("mean_speed", "mean"), collision=("collision_rate", "mean")).reset_index()
        t["order"] = t["reward"].map(MAIN_REWARDS.index)
        pool = t[t["speed"] >= floor]
        pool = pool if not pool.empty else t
        best = pool.sort_values(["collision", "speed", "order"], ascending=[True, False, True]).iloc[0]
        rows.append({"algo": algo, "shield_test": bool(shield), "reward": best["reward"]})
    return pd.DataFrame(rows, columns=cols)


def _triple(values: np.ndarray, label: str) -> dict:
    s = summarize(values)
    return {f"{label}_iqm": s["iqm"], f"{label}_lo": s["ci_low"], f"{label}_hi": s["ci_high"]}


def _baseline_row(row: pd.Series, metrics: dict[str, str], extra: bool = False) -> dict:
    """Baselines have no training seeds: n_seeds = 1, Wilson bounds for collision_rate, the value elsewhere."""
    out = {"n_seeds": 1}
    for label, col in metrics.items():
        v = float(row[col])
        out.update({f"{label}_iqm": v, f"{label}_lo": v, f"{label}_hi": v})
        if extra:
            out.update({f"{label}_mean": v, f"{label}_std": 0.0})
    lo, hi = wilson_interval(int(row["crashes"]), int(row["episodes"]))
    out.update({"collision_rate_lo": lo, "collision_rate_hi": hi})
    return out


def t0(runs: pd.DataFrame, select_runs: pd.DataFrame, cfg: ProjectConfig) -> pd.DataFrame:
    metrics = {"collision_rate": "collision_rate", "mean_speed": "mean_speed", "near_rate": _near(cfg)}
    cols = (["label", "kind", "algo", "reward", "shield_test", "test_density", "n_seeds"]
            + [f"{m}_{s}" for m in metrics for s in ("iqm", "lo", "hi")]
            + ["collision_pct_change", "collision_abs_change", "speed_pct_change", "near_pct_change"])
    rows = []
    m = _main(runs)
    for b in best_configs(select_runs, cfg).itertuples():
        label = f"{LABELS.get(b.algo, b.algo)} {b.reward} ({'shield' if b.shield_test else 'no shield'})"
        g = m[(m["algo"] == b.algo) & (m["reward"] == b.reward)]
        for density in DENSITIES:
            gd = _at(g, density, b.shield_test)
            if gd.empty:
                continue
            row = {"label": label, "kind": "run", "algo": b.algo, "reward": b.reward, "shield_test": b.shield_test,
                   "test_density": density, "n_seeds": gd["seed"].nunique()}
            for name, col in metrics.items():
                row.update(_triple(gd[col].to_numpy(dtype=float), name))
            rows.append(row)
    for name in ("ttc_rule", "slower"):
        for density in DENSITIES:
            gd = _at(_baseline(runs, name), density, False)
            if gd.empty:
                continue
            rows.append({"label": f"baseline {name}", "kind": "baseline", "algo": name, "reward": "default",
                         "shield_test": False, "test_density": density, **_baseline_row(gd.iloc[0], metrics)})
    table = pd.DataFrame(rows, columns=cols)
    for i, row in table.iterrows():
        ref = table[(table["algo"] == "ttc_rule") & (table["test_density"] == row["test_density"])]
        if ref.empty:
            continue
        ref = ref.iloc[0]
        table.loc[i, "collision_pct_change"] = pct_change(row["collision_rate_iqm"], ref["collision_rate_iqm"])
        table.loc[i, "collision_abs_change"] = row["collision_rate_iqm"] - ref["collision_rate_iqm"]
        table.loc[i, "speed_pct_change"] = pct_change(row["mean_speed_iqm"], ref["mean_speed_iqm"])
        table.loc[i, "near_pct_change"] = pct_change(row["near_rate_iqm"], ref["near_rate_iqm"])
    return table


def t1(runs: pd.DataFrame, cfg: ProjectConfig) -> pd.DataFrame:
    names = (["collision_rate", "no_crash_rate", "mean_speed", "progress"]
             + [f"near_rate_{t:g}" for t in cfg.thresholds]
             + ["min_ttc", "lane_changes", "lane_reversals", "return_train"])
    metrics = {n: n for n in names}
    cols = ["label", "kind", "algo", "reward", "n_seeds"] + [f"{n}_{s}" for n in names
                                                             for s in ("iqm", "lo", "hi", "mean", "std")]
    rows = []
    if not runs.empty:
        # share of episodes with crashed = False (the assignment's completion measure); not steps >= duration,
        # since a crash can happen on the last step
        runs = runs.assign(no_crash_rate=(runs["episodes"] - runs["crashes"]) / runs["episodes"])
        m = _at(_main(runs), "medium", False)
        for (algo, reward), g in m.groupby(["algo", "reward"], sort=True):
            row = {"label": f"{LABELS.get(algo, algo)} {reward}", "kind": "run", "algo": algo, "reward": reward,
                   "n_seeds": g["seed"].nunique()}
            for n in names:
                s = summarize(g[n].to_numpy(dtype=float))
                row.update({f"{n}_iqm": s["iqm"], f"{n}_lo": s["ci_low"], f"{n}_hi": s["ci_high"],
                            f"{n}_mean": s["mean"], f"{n}_std": s["std"]})
            rows.append(row)
        base = _at(runs[runs["kind"] == "baseline"], "medium", False)
        for _, r in base.sort_values("algo").iterrows():
            rows.append({"label": f"baseline {r['algo']}", "kind": "baseline", "algo": r["algo"],
                         "reward": "default", **_baseline_row(r, metrics, extra=True)})
    return pd.DataFrame(rows, columns=cols)


def t2(runs: pd.DataFrame, cfg: ProjectConfig) -> pd.DataFrame:
    cols = ["algo", "reward", "density", "n_seeds"] + [f"{d}_{s}" for d in DENSITIES for s in ("iqm", "lo", "hi")]
    rows = []
    if not runs.empty:
        keep = ((runs["kind"] == "run") & (runs["shield_train"] == "none") & (runs["variant"] == "default")
                & (runs["obs"] == "kinematics") & runs["reward"].isin(MAIN_REWARDS) & ~runs["shield_test"])
        for (algo, reward, density), g in runs[keep].groupby(["algo", "reward", "density"], sort=True):
            row = {"algo": algo, "reward": reward, "density": density, "n_seeds": g["seed"].nunique()}
            for d in DENSITIES:
                row.update(_triple(g[g["test_density"] == d]["collision_rate"].to_numpy(dtype=float), d))
            rows.append(row)
    return pd.DataFrame(rows, columns=cols)


def steps_to_threshold(curves: pd.DataFrame, metric: str = "return_train", frac: float = 0.9) -> float:
    if curves.empty:
        return float("nan")
    by_step = curves.groupby("step", sort=True)[metric].apply(lambda v: iqm(v.to_numpy(dtype=float)))
    last = float(by_step.iloc[-1])
    if not last > 0:
        return float("nan")
    reached = by_step[by_step >= frac * last]
    return float(reached.index[0])


def steps_to_level(curves: pd.DataFrame, level: float, metric: str = "return_default") -> tuple[float, int, int]:
    """First step at which the IQM over seeds of `metric` reaches `level` (NaN if never), and how many seeds' own
    curves reach it at some step, out of how many seeds."""
    by_step = curves.groupby("step", sort=True)[metric].apply(lambda v: iqm(v.to_numpy(dtype=float)))
    reached = by_step[by_step >= level]
    per_seed = curves.groupby("seed")[metric].max() >= level
    return (float(reached.index[0]) if len(reached) else float("nan")), int(per_seed.sum()), int(len(per_seed))


def grad_steps_per_env_step(cfg: ProjectConfig, algo: str) -> float:
    """Gradient steps per environment step of the default parameters: DDQN (after learning_starts) makes
    updates_per_step; PPO makes n_epochs passes over minibatches of each n_steps rollout."""
    p = cfg.algo_params(algo, "default")
    if algo == "ddqn":
        return float(p.get("updates_per_step", 1))
    return p["n_epochs"] * math.ceil(p["n_steps"] / p["minibatch_size"]) / p["n_steps"]


LEVEL_BASELINES = ("ttc_rule", "idle")   # T3's common levels: their return_default on the curves' seeds


def t3(run_meta: pd.DataFrame, runs: pd.DataFrame, curves: pd.DataFrame, cfg: ProjectConfig,
       levels: dict[str, float] | None = None) -> pd.DataFrame:
    cols = (["algo", "total_steps", "train_seconds", "steps_per_second", "infer_ms", "steps_to_90pct",
             "grad_steps_per_env_step"]
            + [f"{c}_{b}" for b in LEVEL_BASELINES for c in ("level", "steps_to", "seeds_reaching")])
    rows = []
    if run_meta.empty:
        return pd.DataFrame(columns=cols)
    for algo in sorted(run_meta["algo"].unique()):
        timing = run_meta[(run_meta["algo"] == algo) & (run_meta["variant"] == "timing")]
        ev = runs[(runs["kind"] == "run") & (runs["algo"] == algo) & (runs["variant"] == "timing")] \
            if not runs.empty else runs
        ev = _at(ev, "medium", False) if not ev.empty else ev
        c = curves
        if not c.empty:
            c = c[(c["algo"] == algo) & (c["reward"] == "default") & (c["density"] == "medium")
                  & (c["shield_train"] == "none") & (c["variant"] == "default") & (c["obs"] == "kinematics")]
        nan = float("nan")
        row = {"algo": algo,
               "total_steps": float(timing["total_steps"].mean()) if not timing.empty else nan,
               "train_seconds": float(timing["train_seconds"].mean()) if not timing.empty else nan,
               "steps_per_second": float(timing["steps_per_second"].mean()) if not timing.empty else nan,
               "infer_ms": float(ev["infer_ms"].mean()) if not ev.empty else nan,
               "steps_to_90pct": steps_to_threshold(c),
               "grad_steps_per_env_step": grad_steps_per_env_step(cfg, algo)}
        for b in LEVEL_BASELINES:
            level = (levels or {}).get(b, nan)
            row[f"level_{b}"] = level
            if c.empty or math.isnan(level):
                row[f"steps_to_{b}"] = "no curves" if c.empty else "level not measured"
                row[f"seeds_reaching_{b}"] = ""
                continue
            step, reached, total = steps_to_level(c, level)
            row[f"steps_to_{b}"] = (f"not reached in {int(c['step'].max())} steps" if math.isnan(step)
                                    else f"{int(step)}")
            row[f"seeds_reaching_{b}"] = f"{reached}/{total}"
        rows.append(row)
    return pd.DataFrame(rows, columns=cols)


def t4(failures: pd.DataFrame) -> pd.DataFrame:
    keys = ["algo", "reward", "test_density", "shield_test", "category_used"]
    if failures.empty:
        return pd.DataFrame(columns=keys + ["count", "confirmed"])
    f = failures.copy()
    filled = f["category"].fillna("").astype(str).str.strip() != ""
    f["category_used"] = np.where(filled, f["category"], f["suggested"])
    f["confirmed"] = filled.astype(int)
    return (f.groupby(keys, sort=True).agg(count=("eval_seed", "size"), confirmed=("confirmed", "sum"))
            .reset_index())


def t5(cfg: ProjectConfig) -> pd.DataFrame:
    rows = [{"reward": name, "normalize": spec.normalize, **sanity_row(spec, cfg.env_base), "assessment": ""}
            for name, spec in cfg.rewards.items()]
    return pd.DataFrame(rows)


def _cell(v):
    return v if isinstance(v, (bool, int, float, str)) else json.dumps(v)


def t6(cfg: ProjectConfig, run_meta: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for algo in sorted(cfg.algos):
        for k, v in cfg.algo_params(algo, "default").items():
            rows.append({"algo": algo, "parameter": k, "value": _cell(v)})
        steps = run_meta[(run_meta["algo"] == algo) & (run_meta["variant"] == "default")]["total_steps"] \
            if not run_meta.empty else pd.Series(dtype=float)
        values = sorted({int(s) for s in steps})
        rows.append({"algo": algo, "parameter": "total_steps",
                     "value": values[0] if len(values) == 1 else (", ".join(map(str, values)) or "")})
    return pd.DataFrame(rows, columns=["algo", "parameter", "value"])


def write_table(df: pd.DataFrame, out_dir: Path, name: str) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / f"{name}.csv", index=False)
    (out_dir / f"{name}.md").write_text(df.to_markdown(index=False) + "\n", encoding="utf-8")
