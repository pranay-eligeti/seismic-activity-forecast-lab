"""Probabilistic and ranking metrics for monthly cell forecasts."""
import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

EPS = 1e-6


def clip(p):
    return np.clip(p, EPS, 1 - EPS)


def topk_hits(y, p, k):
    """Expected positives captured by the k highest scores, ties broken uniformly."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    if not 1 <= k <= len(p):
        raise ValueError("k must be between 1 and the number of cells.")
    cut = np.sort(p)[::-1][k - 1]
    above, tied = p > cut, p == cut
    return float(y[above].sum() + y[tied].sum() * (k - above.sum()) / tied.sum())


def hit_rate(y_by_month, p_by_month, k):
    """Share of all positive cell-months that fell in that month's top-k cells."""
    total = y_by_month.sum()
    if not total:
        return float("nan")
    return float(sum(topk_hits(y, p, k) for y, p in zip(y_by_month, p_by_month)) / total)


def evaluate(y, p, n_cells, ks):
    y, p = np.asarray(y), clip(np.asarray(p, float))
    y_m, p_m = y.reshape(-1, n_cells), p.reshape(-1, n_cells)
    out = dict(log_loss=float(log_loss(y, p, labels=[0, 1])),
               brier=float(brier_score_loss(y, p)),
               roc_auc=float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else None,
               pr_auc=float(average_precision_score(y, p)) if y.sum() else None,
               mean_predicted=float(p.mean()), observed_rate=float(y.mean()))
    for k in ks:
        out[f"hit_rate_top{k}"] = hit_rate(y_m, p_m, k)
    return out


def monthly_log_loss(y, p, n_cells):
    y, p = np.asarray(y, float), clip(np.asarray(p, float))
    loss = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    return loss.reshape(-1, n_cells).mean(axis=1)


def bootstrap_difference(a, b, samples=5000, seed=0):
    """95% interval for mean(a - b), resampling whole months."""
    d = np.asarray(a) - np.asarray(b)
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), (samples, len(d)))].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return dict(mean=float(d.mean()), ci95_low=float(low), ci95_high=float(high),
                months=len(d), samples=samples)
