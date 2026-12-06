"""Pure statistics for the critic (numpy, float64, no torch). A statistic that is undefined returns None.

explained_variance   EV = 1 - Var(target - pred) / Var(target): 1 for perfect predictions, 0 for any constant
mse / mae            mean squared / absolute error; rollout_mse_macro: the mean over rollouts of each one's MSE
bootstrap_ci         percentile bootstrap over resampled rows (with *_rows statistics: one value per replicate)
ols                  slope and intercept of the least-squares line y = intercept + slope * x
binomial_noise_ceiling  the EV a perfect predictor of p reaches against p_hat estimated from n samples
spearman             rank correlation, ties averaged
td_deltas            delta_t = V(s_{t+1}) - V(s_t), last delta_{T-1} = R - V(s_{T-1}) (gamma = lambda = 1)
td_advantages        A_t = R - V(s_t) = sum of delta_j for j = t..T-1 (gamma = lambda = 1)
position_bins / relative_bins / ev_by_bin / calibration   the final evaluation's breakdowns
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def _arr(x) -> np.ndarray:
    return np.asarray(x, dtype=np.float64).ravel()


def _pair(x, y) -> tuple[np.ndarray, np.ndarray]:
    a, b = _arr(x), _arr(y)
    if a.shape != b.shape:
        raise ValueError(f"length mismatch: {a.size} vs {b.size}")
    return a, b


def explained_variance(target, pred) -> float | None:
    """1 - Var(target - pred) / Var(target), population variances. None with < 2 values or a constant target.

    A constant offset in ``pred`` does not lower EV (it measures how much of the target's spread is explained),
    so report an MSE next to it.
    """
    t, p = _pair(target, pred)
    if t.size < 2:
        return None
    var_t = float(t.var())
    if not var_t > 0:
        return None
    return float(1.0 - (t - p).var() / var_t)


def mse(target, pred) -> float | None:
    t, p = _pair(target, pred)
    return float(np.mean((t - p) ** 2)) if t.size else None


def mae(target, pred) -> float | None:
    t, p = _pair(target, pred)
    return float(np.mean(np.abs(t - p))) if t.size else None


def rollout_mse_macro(rewards: Sequence[float], values: Sequence) -> dict:
    """Each rollout's MSE of V(s_t) against its reward R, then the mean over rollouts: every rollout weighs the same,
    where the token-pooled MSE weighs long ones more. Empty rollouts are left out and counted."""
    per = [float(np.mean((float(r) - _arr(v)) ** 2)) for r, v in zip(rewards, values) if v is not None and len(v)]
    return {"mse": float(np.mean(per)) if per else None, "n_rollouts": len(per),
            "n_empty": sum(1 for v in values if v is None or not len(v))}


def explained_variance_rows(target: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """explained_variance of each row (bootstrap replicates); NaN where the row's target is constant."""
    flat = np.ptp(target, axis=1) == 0  # tested exactly, as in ols
    var = np.where(flat, 1.0, target.var(axis=1))
    return np.where(flat, np.nan, 1.0 - (target - pred).var(axis=1) / var)


def mse_rows(target: np.ndarray, pred: np.ndarray) -> np.ndarray:
    return ((target - pred) ** 2).mean(axis=1)


def mean_rows(x: np.ndarray) -> np.ndarray:
    return x.mean(axis=1)


def bootstrap_ci(statistic, arrays: Sequence, replicates: int, seed: int,
                 percentiles: tuple[float, float] = (2.5, 97.5), chunk: int = 1000) -> dict:
    """Percentile bootstrap: resample the rows (prompts, problems) of ``arrays`` together, with replacement,
    ``replicates`` times from numpy's default_rng(seed). ``statistic`` takes the resampled arrays, each shaped
    (replicates in this chunk, n), and returns one value per replicate; NaN marks a degenerate replicate (e.g. a
    constant target), which is dropped and counted. Returns low/high (None if every replicate is degenerate)."""
    data = [_arr(a) for a in arrays]
    n = data[0].size
    if n == 0 or any(a.size != n for a in data):
        raise ValueError(f"bootstrap needs equal, non-empty arrays, got sizes {[a.size for a in data]}")
    rng = np.random.default_rng(seed)
    values = []
    for start in range(0, replicates, chunk):
        idx = rng.integers(0, n, size=(min(chunk, replicates - start), n))
        values.append(np.asarray(statistic(*[a[idx] for a in data]), dtype=np.float64))
    v = np.concatenate(values)
    kept = v[np.isfinite(v)]
    low, high = [float(x) for x in np.percentile(kept, percentiles)] if kept.size else [None, None]
    return {"low": low, "high": high, "percentiles": list(percentiles), "replicates": replicates, "seed": seed,
            "n_degenerate": int(v.size - kept.size)}


def ols(x, y) -> tuple[float | None, float | None]:
    """(slope, intercept) of the least-squares line y = intercept + slope * x; (None, None) with < 2 points or a
    constant x."""
    a, b = _pair(x, y)
    # a flat x tested exactly: the variance of copies of a value like 0.483 is a rounding residue, not 0
    if a.size < 2 or not float(np.ptp(a)) > 0:
        return None, None
    slope = float(np.mean((a - a.mean()) * (b - b.mean())) / a.var())
    return slope, float(b.mean() - slope * a.mean())


def binomial_noise_ceiling(p_hat, n: int) -> float | None:
    """1 - mean(p_hat (1 - p_hat) / (n - 1)) / Var(p_hat), over prompts.

    p_hat (1 - p_hat) / (n - 1) is an unbiased estimate of the binomial variance p (1 - p) / n of one prompt's
    p_hat, so this is the share of Var(p_hat) across prompts that is signal: the EV that V = p (exactly right)
    would reach against these noisy p_hat. None with < 2 prompts or a constant p_hat.
    """
    if n < 2:
        raise ValueError(f"the noise ceiling needs n >= 2 samples per prompt, got {n}")
    p = _arr(p_hat)
    if p.size < 2:
        return None
    var = float(p.var())
    if not var > 0:
        return None
    return float(1.0 - np.mean(p * (1.0 - p) / (n - 1)) / var)


def rankdata(a) -> np.ndarray:
    """1-based ranks; tied values share the mean of their ranks (scipy.stats.rankdata(method="average"))."""
    x = _arr(a)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(x.size, dtype=np.float64)
    ranks[order] = np.arange(1, x.size + 1, dtype=np.float64)
    _, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    return np.bincount(inverse, weights=ranks)[inverse] / counts[inverse]


def spearman(x, y) -> float | None:
    """Spearman's rho: Pearson correlation of the average ranks. None with < 2 values or a constant side."""
    a, b = _pair(x, y)
    if a.size < 2:
        return None
    ra, rb = rankdata(a), rankdata(b)
    ra -= ra.mean()
    rb -= rb.mean()
    denom = float(np.sqrt((ra * ra).sum() * (rb * rb).sum()))
    if not denom > 0:
        return None
    return float((ra * rb).sum() / denom)


def td_deltas(values, reward: float) -> np.ndarray:
    """delta_t = V(s_{t+1}) - V(s_t) for t < T-1 and delta_{T-1} = R - V(s_{T-1}).

    gamma = lambda = 1 and no intermediate rewards: the deltas telescope, sum_t delta_t = R - V(s_0).
    """
    v = _arr(values)
    d = np.empty_like(v)
    if v.size:
        d[:-1] = v[1:] - v[:-1]
        d[-1] = float(reward) - v[-1]
    return d


def td_advantages(values, reward: float) -> np.ndarray:
    """A_t = R - V(s_t): with gamma = lambda = 1 and no intermediate rewards, the sum of td_deltas from t to the
    end (the terminal one is R - V(s_{T-1}), as in td_deltas)."""
    return float(reward) - _arr(values)


def position_bins(positions, edges: Sequence[int]) -> tuple[np.ndarray, list[str]]:
    """Bin index per absolute completion position: [edges[i], edges[i+1]), the last bin closed on the right.

    edges [0, 1, 16, 64, 256, 1024, 2048] give [0], [1,16), [16,64), [64,256), [256,1024), [1024,2048].
    Positions outside every bin get -1.
    """
    e = [int(x) for x in edges]
    if len(e) < 2 or any(b <= a for a, b in zip(e, e[1:])):
        raise ValueError(f"bin edges must increase, got {list(edges)}")
    pos = np.asarray(positions, dtype=np.int64).ravel()
    idx = np.searchsorted(np.asarray(e[1:-1]), pos, side="right")
    idx[(pos < e[0]) | (pos > e[-1])] = -1
    labels = []
    for i, (lo, hi) in enumerate(zip(e, e[1:])):
        last = i == len(e) - 2
        labels.append(f"[{lo}]" if hi == lo + 1 and not last else f"[{lo},{hi}{']' if last else ')'}")
    return idx, labels


def relative_bins(positions, lengths, n_bins: int = 10) -> tuple[np.ndarray, list[str]]:
    """Bin index of t / T (t = position, T = the sequence's length) in n_bins equal slices of [0, 1)."""
    pos, length = np.asarray(positions, dtype=np.float64).ravel(), np.asarray(lengths, dtype=np.float64).ravel()
    idx = np.minimum((pos / np.maximum(length, 1.0) * n_bins).astype(np.int64), n_bins - 1)
    labels = [f"[{i / n_bins:.1f},{(i + 1) / n_bins:.1f})" for i in range(n_bins)]
    return idx, labels


def ev_by_bin(bin_index, labels: Sequence[str], target, pred) -> list[dict]:
    """Per bin: token count, EV and MSE of pred against target."""
    idx = np.asarray(bin_index).ravel()
    t, p = _pair(target, pred)
    rows = []
    for b, label in enumerate(labels):
        sel = idx == b
        rows.append({"bin": label, "n_tokens": int(sel.sum()), "ev": explained_variance(t[sel], p[sel]),
                     "mse": mse(t[sel], p[sel]), "mean_v": float(p[sel].mean()) if sel.any() else None,
                     "mean_target": float(t[sel].mean()) if sel.any() else None})
    return rows


def calibration(pred, target, n_bins: int = 10) -> dict:
    """Equal-count bins of ``pred`` (sorted): mean pred vs mean target per bin, and their mean absolute gap."""
    p, t = _pair(pred, target)
    if p.size == 0:
        return {"bins": [], "mean_abs_gap": None}
    order = np.argsort(p, kind="mergesort")
    bins = []
    for chunk in np.array_split(order, min(n_bins, p.size)):
        bins.append({"n": int(chunk.size), "v_min": float(p[chunk].min()), "v_max": float(p[chunk].max()),
                     "mean_v": float(p[chunk].mean()), "mean_target": float(t[chunk].mean())})
    return {"bins": bins, "mean_abs_gap": float(np.mean([abs(b["mean_v"] - b["mean_target"]) for b in bins]))}
