"""IQM, percentile bootstrap, Wilson interval and the comparisons used by the hypothesis rules."""
import warnings

import numpy as np
from scipy import stats as sps


def iqm(x, axis=None):
    """Interquartile mean: mean of the middle 50 % (scipy trim_mean with 25 % cut on each side)."""
    value = sps.trim_mean(np.asarray(x, dtype=float), 0.25, axis=axis)
    return float(value) if axis is None else value


def _stat_rows(stat, samples: np.ndarray) -> np.ndarray:
    try:
        return np.asarray(stat(samples, axis=1), dtype=float)
    except TypeError:
        return np.array([stat(row) for row in samples], dtype=float)


def _bounds(values: np.ndarray, level: float) -> tuple[float, float]:
    return (float(np.percentile(values, 100 * (1 - level) / 2)),
            float(np.percentile(values, 100 * (1 + level) / 2)))


def bootstrap_ci(x, stat=np.mean, n_boot: int = 10_000, level: float = 0.95, seed: int = 0) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    samples = x[rng.integers(0, len(x), size=(n_boot, len(x)))]
    return _bounds(_stat_rows(stat, samples), level)


def summarize(x, seed: int = 0) -> dict:
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n == 0:
        nan = float("nan")
        return {"n": 0, "mean": nan, "std": nan, "iqm": nan, "ci_low": nan, "ci_high": nan}
    if n == 1:
        v = float(x[0])
        return {"n": 1, "mean": v, "std": 0.0, "iqm": v, "ci_low": v, "ci_high": v}
    lo, hi = bootstrap_ci(x, stat=iqm, seed=seed)
    return {"n": n, "mean": float(x.mean()), "std": float(x.std(ddof=1)), "iqm": iqm(x), "ci_low": lo, "ci_high": hi}


def wilson_interval(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    z = sps.norm.ppf((1 + level) / 2)
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return float(max(0.0, center - half)), float(min(1.0, center + half))


def prob_improvement(x, y) -> float:
    """P(X > Y) + 0.5 P(X = Y) over all pairs."""
    x, y = np.asarray(x, dtype=float)[:, None], np.asarray(y, dtype=float)[None, :]
    return float(np.mean((x > y) + 0.5 * (x == y)))


def mann_whitney_p(x, y) -> float:
    values = np.concatenate([np.asarray(x, dtype=float), np.asarray(y, dtype=float)])
    if np.all(values == values[0]):
        return 1.0
    return float(sps.mannwhitneyu(x, y, alternative="two-sided").pvalue)


def diff_ci(x, y, paired: bool, n_boot: int = 10_000, level: float = 0.95,
            seed: int = 0) -> tuple[float, float, float]:
    """Difference of means mean(x) - mean(y) with a percentile bootstrap interval."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    d = float(x.mean() - y.mean())
    rng = np.random.default_rng(seed)
    if paired:
        diffs = x - y
        boots = diffs[rng.integers(0, len(diffs), size=(n_boot, len(diffs)))].mean(axis=1)
    else:
        bx = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
        by = y[rng.integers(0, len(y), size=(n_boot, len(y)))].mean(axis=1)
        boots = bx - by
    lo, hi = _bounds(boots, level)
    return d, lo, hi


def intervals_overlap(a: tuple[float, float], b: tuple[float, float]) -> bool:
    return bool(a[0] <= b[1] and b[0] <= a[1])


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(sps.spearmanr(x, y).statistic)


def spearman_ci(x, y, groups, n_boot: int = 10_000, level: float = 0.95,
                seed: int = 0) -> tuple[float, float, float]:
    """Spearman rho on all points; CI from resampling whole groups (seeds) with replacement."""
    x, y, groups = np.asarray(x, dtype=float), np.asarray(y, dtype=float), np.asarray(groups)
    rho = _spearman(x, y)
    nan = float("nan")
    if np.isnan(rho):
        return nan, nan, nan
    labels = np.unique(groups)
    members = [np.flatnonzero(groups == g) for g in labels]
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        idx = np.concatenate([members[i] for i in rng.integers(0, len(labels), size=len(labels))])
        r = _spearman(x[idx], y[idx])
        if not np.isnan(r):
            boots.append(r)
    if not boots:
        return rho, nan, nan
    lo, hi = _bounds(np.asarray(boots), level)
    return rho, lo, hi
