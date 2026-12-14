"""Pre-registered decision rules for H1a, H1b, H2, H3a and H3b (spec K7), plus the descriptive Q4 and E4b tables."""
import itertools

import numpy as np
import pandas as pd

from src.config import ProjectConfig
from src.eval.aggregate import MAIN_REWARDS, main_runs
from src.eval.evaluate import SCORING_REWARDS
from src.eval.stats import diff_ci, intervals_overlap, mann_whitney_p, prob_improvement, spearman_ci, summarize

NAN = float("nan")


def _main(runs: pd.DataFrame) -> pd.DataFrame:
    m = main_runs(runs)
    return m[m["reward"].isin(MAIN_REWARDS)]


def _at(runs: pd.DataFrame, density: str, shield: bool) -> pd.DataFrame:
    return runs[(runs["test_density"] == density) & (runs["shield_test"] == shield)]


def _paired(a: pd.DataFrame, b: pd.DataFrame, metric: str) -> tuple[np.ndarray, np.ndarray]:
    m = a[["seed", metric]].merge(b[["seed", metric]], on="seed", suffixes=("_a", "_b"))
    return m[f"{metric}_a"].to_numpy(dtype=float), m[f"{metric}_b"].to_numpy(dtype=float)


def _compare(x: np.ndarray, y: np.ndarray, paired: bool) -> dict:
    """mean(x) - mean(y) with its bootstrap interval, and whether the two IQM intervals overlap."""
    d, lo, hi = diff_ci(x, y, paired=paired)
    sx, sy = summarize(x), summarize(y)
    overlap = intervals_overlap((sx["ci_low"], sx["ci_high"]), (sy["ci_low"], sy["ci_high"]))
    return {"diff": d, "diff_lo": lo, "diff_hi": hi, "overlap": overlap}


def _increased(row, cfg: ProjectConfig, above: float = 0.0) -> bool:
    if cfg.decision_rule == "ci_overlap":
        return (not row["overlap"]) and row["diff"] > above
    return row["diff_lo"] > above


def _decreased(row, cfg: ProjectConfig) -> bool:
    if cfg.decision_rule == "ci_overlap":
        return (not row["overlap"]) and row["diff"] < 0
    return row["diff_hi"] < 0


def _e2_rewards(cfg: ProjectConfig) -> list[str]:
    out = []
    for block in cfg.experiments.get("E2", []):
        out += [r for r in block["rewards"] if r not in out]
    return out


def h1a(runs: pd.DataFrame, cfg: ProjectConfig) -> pd.DataFrame:
    rewards = _e2_rewards(cfg)
    m = main_runs(runs)
    m = _at(m[m["reward"].isin(rewards)], "medium", False)
    rows = []
    for algo, g in m.groupby("algo", sort=True):
        complete = [s for s, gs in g.groupby("seed") if set(gs["reward"]) >= set(rewards)]
        g = g[g["seed"].isin(complete)]
        if g.empty:
            continue
        w = g["reward"].map(lambda r: abs(cfg.rewards[r].weights.get("collision", 0.0))).to_numpy(dtype=float)
        rc = spearman_ci(w, g["collision_rate"].to_numpy(dtype=float), g["seed"].to_numpy())
        rs = spearman_ci(w, g["mean_speed"].to_numpy(dtype=float), g["seed"].to_numpy())
        ok = bool(rc[2] < 0 and rs[2] < 0)
        rows.append({"algo": algo, "n_runs": len(g), "rho_collision": rc[0], "rho_collision_lo": rc[1],
                     "rho_collision_hi": rc[2], "rho_speed": rs[0], "rho_speed_lo": rs[1], "rho_speed_hi": rs[2],
                     "verdict": "supported" if ok else "rejected"})
    return pd.DataFrame(rows, columns=["algo", "n_runs", "rho_collision", "rho_collision_lo", "rho_collision_hi",
                                       "rho_speed", "rho_speed_lo", "rho_speed_hi", "verdict"])


def h1b(runs: pd.DataFrame, cfg: ProjectConfig) -> pd.DataFrame:
    m = _at(_main(runs), "medium", False)
    frames = []
    for r in SCORING_REWARDS:
        t = m.groupby(["algo", "reward"], sort=True).agg(mean_return=(f"return_{r}", "mean"), rps=(f"rps_{r}", "mean"),
                                                         collision_rate=("collision_rate", "mean")).reset_index()
        t.insert(0, "scoring_reward", r)
        t["rank_return"] = t["mean_return"].rank(method="min", ascending=False).astype(int)
        t["rank_safety"] = t["collision_rate"].rank(method="min", ascending=True).astype(int)
        frames.append(t)
    cols = ["scoring_reward", "algo", "reward", "mean_return", "rps", "collision_rate", "rank_return", "rank_safety"]
    return pd.concat(frames, ignore_index=True)[cols] if not m.empty else pd.DataFrame(columns=cols)


def h1b_pairs(runs: pd.DataFrame, cfg: ProjectConfig) -> pd.DataFrame:
    """Per scoring reward and pair of configurations (algo/reward): return and collision-rate differences of the
    higher-return side minus the other, each with an independent two-sample bootstrap interval over seeds (the two
    sides are different runs). `conflict`: the higher-return side collides more and neither interval contains 0."""
    m = _at(_main(runs), "medium", False)
    groups = {f"{a}/{r}": g for (a, r), g in m.groupby(["algo", "reward"], sort=True)}
    rows = []
    for r in SCORING_REWARDS:
        for (ka, ga), (kb, gb) in itertools.combinations(groups.items(), 2):
            if ga[f"return_{r}"].mean() < gb[f"return_{r}"].mean():
                (ka, ga), (kb, gb) = (kb, gb), (ka, ga)
            dr, rlo, rhi = diff_ci(ga[f"return_{r}"], gb[f"return_{r}"], paired=False)
            dc, clo, chi = diff_ci(ga["collision_rate"], gb["collision_rate"], paired=False)
            rows.append({"scoring_reward": r, "higher": ka, "lower": kb, "return_diff": dr, "return_lo": rlo,
                         "return_hi": rhi, "collision_diff": dc, "collision_lo": clo, "collision_hi": chi,
                         "conflict": bool(rlo > 0 and clo > 0)})
    return pd.DataFrame(rows, columns=["scoring_reward", "higher", "lower", "return_diff", "return_lo", "return_hi",
                                       "collision_diff", "collision_lo", "collision_hi", "conflict"])


def _density_diff(runs: pd.DataFrame, metric: str, shield: bool, hi_density: str, lo_density: str) -> pd.DataFrame:
    rows = []
    for (algo, reward), g in runs.groupby(["algo", "reward"], sort=True):
        x, y = _paired(_at(g, hi_density, shield), _at(g, lo_density, shield), metric)
        if len(x) == 0:
            continue
        rows.append({"algo": algo, "reward": reward, "n": len(x), lo_density: float(y.mean()),
                     hi_density: float(x.mean()), **_compare(x, y, paired=True)})
    return pd.DataFrame(rows, columns=["algo", "reward", "n", lo_density, hi_density, "diff", "diff_lo", "diff_hi",
                                       "overlap"])


def _floor(runs: pd.DataFrame, density: str) -> float:
    """Collision rate of the always-SLOWER baseline at `density`, no shield: what no policy can avoid there."""
    b = _at(runs[(runs["kind"] == "baseline") & (runs["algo"] == "slower")], density, False)
    return float(b["collision_rate"].mean()) if len(b) else NAN


def h2(runs: pd.DataFrame, cfg: ProjectConfig) -> pd.DataFrame:
    """Way (b) of K7: each pair's rise from medium to high density is compared with the rise of the floor."""
    table = _density_diff(_main(runs), "collision_rate", False, "high", "medium")
    table["floor_medium"], table["floor_high"] = _floor(runs, "medium"), _floor(runs, "high")
    table["floor_diff"] = table["floor_high"] - table["floor_medium"]
    table["pass_vs_floor"] = [bool(_increased(r, cfg, r["floor_diff"])) for _, r in table.iterrows()]
    table["pass_vs_zero"] = [bool(_increased(r, cfg)) for _, r in table.iterrows()]   # way (a), reported beside
    return table


def h3a(runs: pd.DataFrame, cfg: ProjectConfig) -> pd.DataFrame:
    m = _main(runs)
    rows = []
    for (algo, reward, density), g in m.groupby(["algo", "reward", "test_density"], sort=True):
        on, off = _paired(g[g["shield_test"]], g[~g["shield_test"]], "collision_rate")
        if len(on):
            rows.append({"part": "i", "algo": algo, "reward": reward, "test_density": density,
                         "off": float(off.mean()), "on": float(on.mean()), **_compare(on, off, paired=True)})
    for (algo, density), g in m.groupby(["algo", "test_density"], sort=True):
        b = g[(g["reward"] == "B") & ~g["shield_test"]]["collision_rate"].to_numpy(dtype=float)
        for reward in ("default", "A"):
            s = g[(g["reward"] == reward) & g["shield_test"]]["collision_rate"].to_numpy(dtype=float)
            if len(s) and len(b):
                d, lo, hi = diff_ci(s, b, paired=False)
                rows.append({"part": "ii", "algo": algo, "reward": reward, "test_density": density,
                             "shielded": float(s.mean()), "reward_B": float(b.mean()), "diff": d, "diff_lo": lo,
                             "diff_hi": hi})
    return pd.DataFrame(rows, columns=["part", "algo", "reward", "test_density", "off", "on", "shielded", "reward_B",
                                       "diff", "diff_lo", "diff_hi", "overlap"])


def h3a_part_ii(table: pd.DataFrame) -> pd.DataFrame:
    """Part (ii) of H3a per (algo, reward with shield), from the two-sample intervals of (shielded - reward B
    without shield) at medium and high density: rejected when an interval lies wholly above 0; supported when one
    lies wholly below 0 and none above; otherwise inconclusive (both sides at the floor is no evidence against)."""
    t = table[(table["part"] == "ii") & table["test_density"].isin(["medium", "high"])]
    rows = []
    for (algo, reward), g in t.groupby(["algo", "reward"], sort=True):
        above, below = bool((g["diff_lo"] > 0).any()), bool((g["diff_hi"] < 0).any())
        rows.append({"algo": algo, "reward": reward,
                     "verdict": "rejected" if above else "supported" if below else "inconclusive"})
    return pd.DataFrame(rows, columns=["algo", "reward", "verdict"])


def h3b(runs: pd.DataFrame, cfg: ProjectConfig) -> pd.DataFrame:
    m = _main(runs)
    table = _density_diff(m, "intervention_rate", True, "high", "low")
    for density in ("low", "high"):
        costs = []
        for algo, reward in zip(table["algo"], table["reward"]):
            g = m[(m["algo"] == algo) & (m["reward"] == reward)]
            off, on = _paired(_at(g, density, False), _at(g, density, True), "mean_speed")
            costs.append(float((off - on).mean()) if len(off) else NAN)
        table[f"speed_cost_{density}"] = costs
    return table


def _verdict(rows_ok: list[bool]) -> str:
    if not rows_ok:
        return "no data"
    return "supported" if all(rows_ok) else "rejected"


def verdicts(runs: pd.DataFrame, cfg: ProjectConfig) -> pd.DataFrame:
    rule = cfg.decision_rule
    bound = "overlap == False" if rule == "ci_overlap" else "diff_lo > 0"
    out = []

    t = h1a(runs, cfg)
    detail = "; ".join(f"{r.algo}: rho_collision_hi {r.rho_collision_hi:.2f}, rho_speed_hi {r.rho_speed_hi:.2f}"
                       for r in t.itertuples()) or "no E2 runs with every E2 reward"
    out.append(("H1a", _verdict(list(t["verdict"] == "supported")), "spearman_ci", detail))

    t = h1b_pairs(runs, cfg)
    counts = t.groupby("scoring_reward", sort=False)["conflict"].sum()
    verdict = "no data" if t.empty else ("supported" if counts.any() else "rejected")
    detail = ("pairs where the higher-return configuration collides more, both intervals excluding 0: "
              + ", ".join(f"{r} {int(n)} of {int((t['scoring_reward'] == r).sum())}" for r, n in counts.items())
              ) if not t.empty else "fewer than two main configurations"
    out.append(("H1b", verdict, "two_sample_ci", detail))

    t = h2(runs, cfg)
    ok = t["pass_vs_floor"].tolist()
    if not ok:
        verdict, detail = "no data", "no paired high/medium runs"
    elif np.isnan(t["floor_diff"].iloc[0]):
        verdict, detail = "no data", "the always-SLOWER baseline has no evaluation at medium and high density"
    else:
        failing = [f"{r.algo}/{r.reward}" for r in t.itertuples() if not r.pass_vs_floor]
        verdict = _verdict(ok)
        detail = (f"way (b): {sum(ok)} of {len(ok)} (algo, reward) pairs rise more than the always-SLOWER floor "
                  f"(floor_diff {t['floor_diff'].iloc[0]:.3f})" + (f", failing: {', '.join(failing)}" if failing else "")
                  + f"; way (a): {int(t['pass_vs_zero'].sum())} of {len(ok)} pass {bound}")
    out.append(("H2", verdict, rule, detail))

    t = h3a(runs, cfg)
    part_i = [_decreased(r, cfg) for _, r in t[(t["part"] == "i") & t["test_density"].isin(["medium", "high"])]
              .iterrows()]
    part_ii = h3a_part_ii(t)["verdict"].tolist()
    if not part_i or not part_ii:
        verdict = "no data"
    elif not all(part_i) or "rejected" in part_ii:
        verdict = "rejected"
    else:
        verdict = "supported" if all(v == "supported" for v in part_ii) else "inconclusive"
    detail = (f"part i: {sum(part_i)} of {len(part_i)} rows reduce collisions with the shield; part ii (shield vs "
              f"reward B, two-sample intervals): {part_ii.count('supported')} supported, "
              f"{part_ii.count('inconclusive')} inconclusive, {part_ii.count('rejected')} rejected")
    out.append(("H3a", verdict, rule, detail))

    t = h3b(runs, cfg)
    ok = [_increased(r, cfg) for _, r in t.iterrows()]
    detail = f"{sum(ok)} of {len(ok)} (algo, reward) pairs pass {bound}; smallest diff_lo {t['diff_lo'].min():.3f}" \
        if ok else "no paired high/low runs with shield"
    out.append(("H3b", _verdict(ok), rule, detail))
    return pd.DataFrame(out, columns=["hypothesis", "verdict", "rule", "detail"])


def q4(runs: pd.DataFrame, cfg: ProjectConfig) -> pd.DataFrame:
    m = _at(_main(runs), "medium", False)
    rows = []
    for reward in MAIN_REWARDS:
        g = m[m["reward"] == reward]
        if g.empty:
            continue
        for metric in ("collision_rate", "mean_speed"):
            x = g[g["algo"] == "ddqn"][metric].to_numpy(dtype=float)
            y = g[g["algo"] == "ppo"][metric].to_numpy(dtype=float)
            sx, sy = summarize(x), summarize(y)
            both = len(x) > 0 and len(y) > 0
            rows.append({"reward": reward, "metric": metric, "n_ddqn": len(x), "n_ppo": len(y),
                         "ddqn_iqm": sx["iqm"], "ddqn_lo": sx["ci_low"], "ddqn_hi": sx["ci_high"],
                         "ppo_iqm": sy["iqm"], "ppo_lo": sy["ci_low"], "ppo_hi": sy["ci_high"],
                         "p_ddqn_gt_ppo": prob_improvement(x, y) if both else NAN,
                         "mann_whitney_p": mann_whitney_p(x, y) if both else NAN})
    return pd.DataFrame(rows, columns=["reward", "metric", "n_ddqn", "n_ppo", "ddqn_iqm", "ddqn_lo", "ddqn_hi",
                                       "ppo_iqm", "ppo_lo", "ppo_hi", "p_ddqn_gt_ppo", "mann_whitney_p"])


def shield_training(runs: pd.DataFrame, cfg: ProjectConfig) -> pd.DataFrame:
    keep = ((runs["kind"] == "run") & (runs["reward"] == "default") & (runs["density"] == "medium")
            & (runs["variant"] == "default") & (runs["obs"] == "kinematics"))
    metrics = ("collision_rate", "mean_speed", "intervention_rate")
    rows = []
    keys = ["algo", "shield_train", "shield_test", "test_density"]
    for key, g in runs[keep].groupby(keys, sort=True):
        row = dict(zip(keys, key))
        row["n"] = len(g)
        for metric in metrics:
            s = summarize(g[metric].to_numpy(dtype=float))
            row.update({f"{metric}_iqm": s["iqm"], f"{metric}_lo": s["ci_low"], f"{metric}_hi": s["ci_high"]})
        rows.append(row)
    return pd.DataFrame(rows, columns=keys + ["n"] + [f"{m}_{s}" for m in metrics for s in ("iqm", "lo", "hi")])
