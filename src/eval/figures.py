"""Figures F0-F8 (spec Section 10). Each function returns exactly the data it plotted, one row per point."""
import functools
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch  # noqa: E402
from matplotlib.transforms import offset_copy  # noqa: E402

from src.config import ProjectConfig  # noqa: E402
from src.envs.record import ACTION_NAMES, SHIELD_REASONS  # noqa: E402
from src.eval.aggregate import MAIN_REWARDS, main_runs, summarize_configs  # noqa: E402
from src.eval.evaluate import SCORING_REWARDS  # noqa: E402
from src.eval.stats import summarize  # noqa: E402

ALGO_COLORS = {"ddqn": "#1f77b4", "ppo": "#d62728"}
ALGO_LABELS = {"ddqn": "Double DQN", "ppo": "PPO"}
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
# Categorical slots 2-6 of the dataviz reference palette (validated, light mode); slot 1 blue and slot 8 red are
# left out so that fills for actions and shield reasons are never read as an algorithm colour.
FILLS = ["#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
DARK_LABEL_FILLS = {"#f2a600"}
REWARD_MARKERS = {"default": "o", "A": "s", "B": "^", "C": "D"}
DENSITIES = ("low", "medium", "high")
STYLE = {
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 9, "text.color": INK,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK_2, "axes.titlesize": 10,
    "axes.titlecolor": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.75, "xtick.color": INK_2, "ytick.color": INK_2,
    "legend.frameon": False, "legend.fontsize": 8, "lines.linewidth": 1.5, "lines.solid_capstyle": "round",
}


def caption(n_seeds) -> str:
    return f"IQM over {n_seeds} seeds, 95% percentile-bootstrap CI"


def save(fig, out_dir: Path, name: str) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def _styled(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with plt.rc_context(STYLE):
            return fn(*args, **kwargs)
    return wrapper


def _titles(fig, title: str, subtitle: str | None = None) -> None:
    fig.text(0, 1, title, transform=offset_copy(fig.transFigure, fig=fig, y=16 if subtitle else 4, units="points"),
             ha="left", va="bottom", fontsize=11, color=INK, weight="bold")
    if subtitle:
        fig.text(0, 1, subtitle, transform=offset_copy(fig.transFigure, fig=fig, y=3, units="points"),
                 ha="left", va="bottom", fontsize=9, color=INK_2)


def _n_text(n: pd.Series):
    lo, hi = int(n.min()), int(n.max())
    return lo if lo == hi else f"{lo}-{hi}"


def _main(runs: pd.DataFrame, rewards=MAIN_REWARDS) -> pd.DataFrame:
    if runs.empty:
        return runs
    m = main_runs(runs)
    return m if rewards is None else m[m["reward"].isin(rewards)]


def _at(df: pd.DataFrame, density: str | None = None, shield: bool | None = None) -> pd.DataFrame:
    if df.empty:
        return df
    if density is not None:
        df = df[df["test_density"] == density]
    if shield is not None:
        df = df[df["shield_test"] == shield]
    return df


def _summ(df: pd.DataFrame, metric: str, by: list[str]) -> pd.DataFrame:
    return summarize_configs(df, metric, by).drop(columns=["mean", "std"])


def _reward_order(rewards) -> list[str]:
    return sorted(rewards, key=lambda r: (MAIN_REWARDS.index(r) if r in MAIN_REWARDS else len(MAIN_REWARDS), r))


def _line(ax, x, y, lo, hi, color, marker="o", ls="-", label=None, band=True) -> None:
    ax.plot(x, y, color=color, ls=ls, marker=marker, ms=6, mec="white", mew=1.2, label=label)
    if band:
        ax.fill_between(x, lo, hi, color=color, alpha=0.08, lw=0)


def _rate_axis(ax) -> None:
    """Rates cannot be negative: start the axis at zero, keeping a small margin so markers at 0 stay whole."""
    lo, hi = ax.get_ylim()
    ax.set_ylim(max(lo, -0.03 * hi), hi)


def _density_axis(ax) -> None:
    ax.set_xticks(range(len(DENSITIES)), DENSITIES)
    ax.set_xlabel("test traffic density")


def _err(df: pd.DataFrame, prefix: str) -> np.ndarray:
    return np.clip([df[f"{prefix}_iqm"] - df[f"{prefix}_lo"], df[f"{prefix}_hi"] - df[f"{prefix}_iqm"]], 0, None)


def _algo_legend(ax, algos) -> None:
    ax.legend(handles=[Line2D([], [], color=ALGO_COLORS[a], marker="o", mec="white", label=ALGO_LABELS[a])
                       for a in algos], loc="best")


@_styled
def f0(out_dir: Path) -> pd.DataFrame:
    boxes = {"Agent": (0.0, 1.0), "Meta-action": (1.7, 1.0), "Shield\n(optional)": (3.4, 1.0),
             "highway-v0": (5.1, 1.0), "Observation": (2.55, 0.25), "Reward": (2.55, -0.45)}
    arrows = [("Agent", "Meta-action"), ("Meta-action", "Shield\n(optional)"), ("Shield\n(optional)", "highway-v0"),
              ("highway-v0", "Observation"), ("Observation", "Agent"), ("highway-v0", "Reward"), ("Reward", "Agent")]
    fig, ax = plt.subplots(figsize=(8, 3.2), layout="constrained")
    ax.set_axis_off()
    w, h = 1.25, 0.42
    patches = {}
    for name, (x, y) in boxes.items():
        shield = name.startswith("Shield")
        patches[name] = ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, fc="white", ec=INK_2, lw=1.2,
                                                    boxstyle="round,pad=0.02,rounding_size=0.06",
                                                    ls="--" if shield else "-"))
        ax.text(x, y, name, ha="center", va="center", fontsize=9, color=INK)
    for a, b in arrows:
        ax.add_patch(FancyArrowPatch(boxes[a], boxes[b], patchA=patches[a], patchB=patches[b], arrowstyle="-|>",
                                     mutation_scale=12, color=INK_2, lw=1.2, shrinkA=2, shrinkB=2))
    ax.set_xlim(-0.8, 5.9)
    ax.set_ylim(-0.8, 1.4)
    _titles(fig, "F0 · Agent, optional TTC shield and environment")
    save(fig, out_dir, "F0")
    return pd.DataFrame({"box": [b.replace("\n", " ") for b in boxes]})


@_styled
def f1(curves: pd.DataFrame, train_episodes: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    cols = ["panel", "algo", "step", "n", "iqm", "ci_low", "ci_high"]

    def default_main(df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return df
        return df[(df["reward"] == "default") & (df["density"] == "medium") & (df["shield_train"] == "none")
                  & (df["variant"] == "default") & (df["obs"] == "kinematics")]

    def point(panel, algo, step, values) -> dict:
        s = summarize(np.asarray(values, dtype=float))
        return {"panel": panel, "algo": algo, "step": float(step), "n": s["n"], "iqm": s["iqm"],
                "ci_low": s["ci_low"], "ci_high": s["ci_high"]}

    rows = []
    episodes, curve = default_main(train_episodes), default_main(curves)
    for algo, g in (episodes.groupby("algo", sort=True) if not episodes.empty else []):
        edges = np.linspace(0, g["step"].max(), 21)
        g = g.assign(bin=np.clip(np.searchsorted(edges, g["step"], side="left"), 1, 20))
        per_run = g.groupby(["bin", "subject"])["ret"].mean().reset_index()
        rows += [point("train_return", algo, edges[b], gb["ret"]) for b, gb in per_run.groupby("bin", sort=True)]
    for panel, metric in (("eval_collision_rate", "crashed"), ("eval_mean_speed", "mean_speed")):
        for (algo, step), g in (curve.groupby(["algo", "step"], sort=True) if not curve.empty else []):
            rows.append(point(panel, algo, step, g[metric]))
    df = pd.DataFrame(rows, columns=cols)
    if df.empty:
        return df

    panels = [("train_return", "Training return", "return per episode"),
              ("eval_collision_rate", "Evaluation collision rate", "collision rate (fraction of episodes)"),
              ("eval_mean_speed", "Evaluation mean speed", "mean speed (m/s)")]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), layout="constrained")
    for ax, (panel, title, ylabel) in zip(axes, panels):
        for algo, g in df[df["panel"] == panel].groupby("algo", sort=True):
            _line(ax, g["step"], g["iqm"], g["ci_low"], g["ci_high"], ALGO_COLORS[algo], label=ALGO_LABELS[algo])
        ax.set_title(title, loc="left")
        ax.set_xlabel("environment steps")
        ax.set_ylabel(ylabel)
        if panel == "eval_collision_rate":
            _rate_axis(ax)
    _algo_legend(axes[0], sorted(df["algo"].unique()))
    _titles(fig, "F1 · Learning curves, reward: default", caption(_n_text(df["n"])))
    save(fig, out_dir, "F1")
    return df


def _e2_rewards(cfg: ProjectConfig) -> list[str]:
    out = []
    for block in cfg.experiments.get("E2", []):
        out += [r for r in block["rewards"] if r not in out]
    return out


def _speed_collision(m: pd.DataFrame, speed: str, collision: str, by: list[str]) -> pd.DataFrame:
    sp = _summ(m, speed, by).rename(columns={"iqm": "speed_iqm", "ci_low": "speed_lo", "ci_high": "speed_hi"})
    co = _summ(m, collision, by).drop(columns="n").rename(
        columns={"iqm": "collision_iqm", "ci_low": "collision_lo", "ci_high": "collision_hi"})
    return sp.merge(co, on=by)


def _scatter(ax, df: pd.DataFrame, xprefix: str) -> None:
    for algo, g in df.groupby("algo", sort=True):
        ax.errorbar(g[f"{xprefix}_iqm"], g["collision_iqm"], xerr=_err(g, xprefix), yerr=_err(g, "collision"),
                    fmt="o", color=ALGO_COLORS[algo], ms=6, mec="white", mew=1.2, elinewidth=1, capsize=0,
                    label=ALGO_LABELS[algo])
        for r in g.itertuples():
            ax.annotate(r.reward, (getattr(r, f"{xprefix}_iqm"), r.collision_iqm), xytext=(5, 4),
                        textcoords="offset points", fontsize=7, color=INK_2)


@_styled
def f2(runs: pd.DataFrame, cfg: ProjectConfig, out_dir: Path) -> pd.DataFrame:
    m = _at(_main(runs, None), "medium", False)
    df = _speed_collision(m, "mean_speed", "collision_rate", ["algo", "reward"]) if not m.empty else pd.DataFrame()
    cols = ["algo", "reward", "n", "speed_iqm", "speed_lo", "speed_hi", "collision_iqm", "collision_lo",
            "collision_hi"]
    df = df.reindex(columns=cols)
    if df.empty:
        return df
    algos = sorted(df["algo"].unique())
    fig, axes = plt.subplots(1, len(algos), figsize=(5.5 * len(algos), 4.5), layout="constrained", sharex=True,
                             sharey=True, squeeze=False)
    chain = sorted(_e2_rewards(cfg), key=lambda r: abs(cfg.rewards[r].weights.get("collision", 0.0)))
    for ax, algo in zip(axes[0], algos):
        g = df[df["algo"] == algo]
        path = g.set_index("reward").reindex([r for r in chain if r in set(g["reward"])])
        if len(path) > 1:
            ax.plot(path["speed_iqm"], path["collision_iqm"], color=ALGO_COLORS[algo], lw=1, alpha=0.5)
        _scatter(ax, g, "speed")
        ax.set_title(ALGO_LABELS[algo], loc="left")
        ax.set_xlabel("mean speed (m/s)")
    axes[0][0].set_ylabel("collision rate (fraction of episodes)")
    _rate_axis(axes[0][0])
    _titles(fig, "F2 · Speed against collisions per reward (test: medium, no shield)",
            caption(_n_text(df["n"])) + "; line joins the E2 rewards by collision weight")
    save(fig, out_dir, "F2")
    return df


@_styled
def f3(runs: pd.DataFrame, cfg: ProjectConfig, out_dir: Path) -> pd.DataFrame:
    m = _at(_main(runs), "medium", False)
    cols = ["scoring_reward", "algo", "reward", "n", "rps_iqm", "rps_lo", "rps_hi", "collision_iqm",
            "collision_lo", "collision_hi"]
    frames = []
    for r in SCORING_REWARDS if not m.empty else []:
        t = _speed_collision(m, f"rps_{r}", "collision_rate", ["algo", "reward"])
        t = t.rename(columns={"speed_iqm": "rps_iqm", "speed_lo": "rps_lo", "speed_hi": "rps_hi"})
        t.insert(0, "scoring_reward", r)
        frames.append(t)
    df = pd.concat(frames, ignore_index=True)[cols] if frames else pd.DataFrame(columns=cols)
    if df.empty:
        return df
    fig, axes = plt.subplots(1, len(SCORING_REWARDS), figsize=(13, 3.6), layout="constrained", sharey=True)
    for ax, r in zip(axes, SCORING_REWARDS):
        _scatter(ax, df[df["scoring_reward"] == r], "rps")
        ax.set_title(f"scored with reward {r}", loc="left")
        ax.set_xlabel("mean reward per step")
    axes[0].set_ylabel("collision rate (fraction of episodes)")
    _rate_axis(axes[0])
    _algo_legend(axes[0], sorted(df["algo"].unique()))
    _titles(fig, "F3 · Return under each scoring reward against collisions (test: medium, no shield)",
            caption(_n_text(df["n"])))
    save(fig, out_dir, "F3")
    return df


def _reward_legend(fig, rewards, extra=()) -> None:
    handles = [Line2D([], [], color=INK_2, marker=REWARD_MARKERS.get(r, "o"), ls="", mec="white", label=f"reward {r}")
               for r in rewards]
    fig.legend(handles=handles + list(extra), loc="outside right upper")


@_styled
def f4(runs: pd.DataFrame, cfg: ProjectConfig, out_dir: Path) -> pd.DataFrame:
    cols = ["kind", "algo", "reward", "test_density", "n", "iqm", "ci_low", "ci_high"]
    m = _at(_main(runs), shield=False)
    if m.empty:
        return pd.DataFrame(columns=cols)
    base = _at(runs[(runs["kind"] == "baseline") & (runs["algo"] == "slower")], shield=False)
    df = pd.concat([_summ(m.assign(kind="run"), "collision_rate", ["kind", "algo", "reward", "test_density"]),
                    _summ(base, "collision_rate", ["kind", "algo", "reward", "test_density"])],
                   ignore_index=True)[cols]
    df["x"] = df["test_density"].map(DENSITIES.index)
    df = df.sort_values(["kind", "algo", "reward", "x"])
    algos = sorted(df.loc[df["kind"] == "run", "algo"].unique())
    fig, axes = plt.subplots(1, len(algos), figsize=(5 * len(algos), 3.8), layout="constrained", sharey=True,
                             squeeze=False)
    floor = df[df["kind"] == "baseline"]
    for ax, algo in zip(axes[0], algos):
        for reward in _reward_order(df.loc[(df["kind"] == "run") & (df["algo"] == algo), "reward"].unique()):
            g = df[(df["kind"] == "run") & (df["algo"] == algo) & (df["reward"] == reward)]
            _line(ax, g["x"], g["iqm"], g["ci_low"], g["ci_high"], ALGO_COLORS[algo],
                  marker=REWARD_MARKERS.get(reward, "o"))
        if not floor.empty:
            ax.plot(floor["x"], floor["iqm"], color=INK_2, ls="--", lw=1.2)
        ax.set_title(ALGO_LABELS[algo], loc="left")
        _density_axis(ax)
    axes[0][0].set_ylabel("collision rate (fraction of episodes)")
    _rate_axis(axes[0][0])
    floor_handle = [Line2D([], [], color=INK_2, ls="--", label="floor: always SLOWER")] if not floor.empty else []
    _reward_legend(fig, _reward_order(df.loc[df["kind"] == "run", "reward"].unique()), floor_handle)
    _titles(fig, "F4 · Collision rate across test densities (no shield)", caption(_n_text(df.loc[df["kind"] == "run",
                                                                                                    "n"])))
    save(fig, out_dir, "F4")
    return df.drop(columns="x").reset_index(drop=True)


@_styled
def f5(runs: pd.DataFrame, cfg: ProjectConfig, out_dir: Path) -> pd.DataFrame:
    cols = ["metric", "algo", "reward", "shield_test", "test_density", "n", "iqm", "ci_low", "ci_high"]
    m = _main(runs, ("default", "A", "B"))
    metrics = {"collision_rate": "collision rate (fraction of episodes)", "mean_speed": "mean speed (m/s)"}
    frames = [_summ(m, metric, ["algo", "reward", "shield_test", "test_density"]).assign(metric=metric)
              for metric in metrics] if not m.empty else []
    df = pd.concat(frames, ignore_index=True)[cols] if frames else pd.DataFrame(columns=cols)
    if df.empty:
        return df
    algos = sorted(df["algo"].unique())
    fig, axes = plt.subplots(2, len(algos), figsize=(5 * len(algos), 6.4), layout="constrained", sharex=True,
                             squeeze=False)
    for i, (metric, ylabel) in enumerate(metrics.items()):
        for j, algo in enumerate(algos):
            ax = axes[i][j]
            for (reward, shield), g in df[(df["metric"] == metric) & (df["algo"] == algo)].groupby(
                    ["reward", "shield_test"]):
                g = g.assign(x=g["test_density"].map(DENSITIES.index)).sort_values("x")
                _line(ax, g["x"], g["iqm"], g["ci_low"], g["ci_high"], ALGO_COLORS[algo],
                      marker=REWARD_MARKERS.get(reward, "o"), ls="--" if shield else "-")
            if i == 0:
                ax.set_title(ALGO_LABELS[algo], loc="left")
            if j == 0:
                ax.set_ylabel(ylabel)
            if metric == "collision_rate":
                _rate_axis(ax)
            _density_axis(ax)
            if i == 0:
                ax.set_xlabel("")
    styles = [Line2D([], [], color=INK_2, ls="-", label="no shield"),
              Line2D([], [], color=INK_2, ls="--", label="shield at test time")]
    _reward_legend(fig, _reward_order(df["reward"].unique()), styles)
    _titles(fig, "F5 · Reward shaping against a test-time shield", caption(_n_text(df["n"])))
    save(fig, out_dir, "F5")
    return df


@_styled
def f6(runs: pd.DataFrame, cfg: ProjectConfig, out_dir: Path) -> pd.DataFrame:
    reasons = [f"int_rate_{r}" for r in SHIELD_REASONS]
    cols = ["algo", "reward", "test_density", "n", "iqm", "ci_low", "ci_high"] + reasons
    m = _at(_main(runs), shield=True)
    if m.empty:
        return pd.DataFrame(columns=cols)
    by = ["algo", "reward", "test_density"]
    df = _summ(m, "intervention_rate", by).merge(m.groupby(by)[reasons].mean().reset_index(), on=by)[cols]
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 3.8), layout="constrained", width_ratios=[1, 1.5])
    for (algo, reward), g in df.groupby(["algo", "reward"]):
        g = g.assign(x=g["test_density"].map(DENSITIES.index)).sort_values("x")
        _line(left, g["x"], g["iqm"], g["ci_low"], g["ci_high"], ALGO_COLORS[algo],
              marker=REWARD_MARKERS.get(reward, "o"))
    _density_axis(left)
    left.set_ylabel("shield interventions (% of steps)")
    _rate_axis(left)
    left.set_title("Intervention rate", loc="left")
    algos = sorted(df["algo"].unique())
    algo_handles = [Line2D([], [], color=ALGO_COLORS[a], label=ALGO_LABELS[a]) for a in algos]
    left.legend(handles=[Line2D([], [], color=INK_2, marker=REWARD_MARKERS.get(r, "o"), ls="", mec="white",
                            label=f"reward {r}") for r in _reward_order(df["reward"].unique())]
            + algo_handles, loc="upper left")

    med = df[df["test_density"] == "medium"].copy()
    med["order"] = med["reward"].map(lambda r: _reward_order(df["reward"].unique()).index(r))
    med = med.sort_values(["algo", "order"])
    x = np.arange(len(med))
    bottom = np.zeros(len(med))
    for color, col in zip(FILLS, reasons):
        right.bar(x, med[col], width=0.55, bottom=bottom, color=color, edgecolor="white", linewidth=1,
                  label=col.replace("int_rate_", "").replace("_", " "))
        bottom += med[col].to_numpy()
    right.set_xticks(x, [f"{ALGO_LABELS[a]}\n{r}" for a, r in zip(med["algo"], med["reward"])], fontsize=7)
    right.set_ylabel("interventions (% of steps)")
    right.set_title("By reason, test density medium", loc="left")
    handles, labels = right.get_legend_handles_labels()
    right.legend(handles[::-1], labels[::-1], loc="upper left", bbox_to_anchor=(1.0, 1.0))
    _titles(fig, "F6 · Shield interventions at test time", caption(_n_text(df["n"])))
    save(fig, out_dir, "F6")
    return df


@_styled
def f7(runs: pd.DataFrame, cfg: ProjectConfig, out_dir: Path) -> pd.DataFrame:
    cols = ["algo", "parameter", "value", "metric", "n", "iqm", "ci_low", "ci_high"]
    if runs.empty:
        return pd.DataFrame(columns=cols)
    keep = ((runs["kind"] == "run") & (runs["reward"] == "C") & (runs["density"] == "medium")
            & (runs["shield_train"] == "none") & (runs["obs"] == "kinematics") & (runs["variant"] != "timing"))
    m = _at(runs[keep], "medium", False)
    rows = []
    for algo, g in m.groupby("algo", sort=True):
        variants = cfg.algos[algo].get("variants", {})
        present = [v for v in variants if v in set(g["variant"]) and v != "default"]
        params = list(dict.fromkeys(p for v in present for p in variants[v]))
        defaults = cfg.algo_params(algo, "default")
        for p in params:
            points = [("default", defaults[p])] + [(v, variants[v][p]) for v in present if p in variants[v]]
            for variant, value in points:
                gv = g[g["variant"] == variant]
                for metric in ("collision_rate", "mean_speed"):
                    if gv.empty:
                        continue
                    s = summarize(gv[metric].to_numpy(dtype=float))
                    rows.append({"algo": algo, "parameter": p, "value": float(value), "metric": metric, "n": s["n"],
                                 "iqm": s["iqm"], "ci_low": s["ci_low"], "ci_high": s["ci_high"]})
    df = pd.DataFrame(rows, columns=cols)
    if df.empty:
        return df
    panels = list(dict.fromkeys(zip(df["algo"], df["parameter"])))
    metrics = {"collision_rate": "collision rate (fraction of episodes)", "mean_speed": "mean speed (m/s)"}
    fig, axes = plt.subplots(2, len(panels), figsize=(2.4 * len(panels), 5.2), layout="constrained", squeeze=False)
    for j, (algo, p) in enumerate(panels):
        for i, (metric, ylabel) in enumerate(metrics.items()):
            ax = axes[i][j]
            g = df[(df["algo"] == algo) & (df["parameter"] == p) & (df["metric"] == metric)].sort_values("value")
            ax.errorbar(g["value"], g["iqm"], yerr=np.clip([g["iqm"] - g["ci_low"], g["ci_high"] - g["iqm"]], 0, None),
                        fmt="-o", color=ALGO_COLORS[algo], ms=6, mec="white", mew=1.2, elinewidth=1, capsize=0)
            if p == "lr":
                ax.set_xscale("log")
            if metric == "collision_rate":
                _rate_axis(ax)
            if i == 0:
                ax.set_title(f"{ALGO_LABELS[algo]}: {p}", loc="left")
            if i == 1:
                ax.set_xlabel(f"{p} (value)")
            if j == 0:
                ax.set_ylabel(ylabel)
    _titles(fig, "F7 · Hyper-parameter sensitivity, reward C (test: medium, no shield)", caption(_n_text(df["n"])))
    save(fig, out_dir, "F7")
    return df


@_styled
def f8(runs: pd.DataFrame, cfg: ProjectConfig, out_dir: Path) -> pd.DataFrame:
    cols = ["algo", "reward", "action", "share"]
    m = _at(_main(runs), "medium", False)
    if m.empty:
        return pd.DataFrame(columns=cols)
    shares = m.groupby(["algo", "reward"])[[f"act_share_{a}" for a in ACTION_NAMES]].mean().reset_index()
    shares["order"] = shares["reward"].map(lambda r: _reward_order(shares["reward"].unique()).index(r))
    shares = shares.sort_values(["algo", "order"]).reset_index(drop=True)
    df = shares.melt(id_vars=["algo", "reward"], value_vars=[f"act_share_{a}" for a in ACTION_NAMES],
                     var_name="action", value_name="share")
    df["action"] = df["action"].str.replace("act_share_", "", regex=False)
    fig, ax = plt.subplots(figsize=(7.5, 4.2), layout="constrained")
    x = np.arange(len(shares))
    bottom = np.zeros(len(shares))
    for color, a in zip(FILLS, ACTION_NAMES):
        values = shares[f"act_share_{a}"].to_numpy()
        ax.bar(x, values, width=0.55, bottom=bottom, color=color, edgecolor="white", linewidth=1, label=a)
        for xi, v, b in zip(x, values, bottom):
            if v >= 0.08:
                ax.text(xi, b + v / 2, f"{v:.0%}", ha="center", va="center", fontsize=7,
                        color="#0b0b0b" if color in DARK_LABEL_FILLS else "white")
        bottom += values
    ax.set_xticks(x, [f"{ALGO_LABELS[a]}\n{r}" for a, r in zip(shares["algo"], shares["reward"])], fontsize=7)
    ax.set_ylabel("share of proposed actions")
    ax.set_ylim(0, 1)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels[::-1], loc="upper left", bbox_to_anchor=(1.0, 1.0))
    _titles(fig, "F8 · Proposed actions per configuration (test: medium, no shield)",
            "mean share over seeds")
    save(fig, out_dir, "F8")
    order = {(a, r): i for i, (a, r) in enumerate(zip(shares["algo"], shares["reward"]))}
    df["o"] = [order[(a, r)] for a, r in zip(df["algo"], df["reward"])]
    return df.sort_values(["o", "action"], key=lambda s: s if s.name == "o" else s.map(ACTION_NAMES.index)
                          ).drop(columns="o").reset_index(drop=True)
