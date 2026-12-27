"""Baselines and models. Settings are chosen on validation months only."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from . import features as F
from .metrics import clip

COUNT_COLUMNS = [F.FEATURES.index(n) for n in
                 ("n25_1", "n25_3", "n25_12", "n30_12", "n30_60", "since_m30",
                  "nb25_1", "nb25_12", "nb30_60")]


def log_counts(X):
    X = np.array(X, float)
    X[:, COUNT_COLUMNS] = np.log1p(X[:, COUNT_COLUMNS])
    return X


def smooth_grid(grid, sigma):
    """Gaussian spatial smoothing (in cell units), renormalised at the edges."""
    if sigma <= 0:
        return grid
    radius = int(np.ceil(3 * sigma))
    kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)

    def blur(a):
        for axis in (0, 1):
            a = np.apply_along_axis(
                lambda v: np.convolve(np.pad(v, radius), kernel, mode="valid"), axis, a)
        return a

    return blur(grid) / blur(np.ones_like(grid))


class Constant:
    """Training base rate for every cell (no spatial information)."""
    def fit(self, cubes, targets):
        self.rate = F.labels(cubes, targets).mean()
        return self

    def predict(self, cubes, targets):
        return np.full(len(targets) * cubes["n30"][0].size, self.rate)


class HistoricalRate:
    """Share of past months with a target event, optionally smoothed in space.

    p = (1 - blend) * smoothed_rate + blend * training_base_rate
    """
    def __init__(self, sigma=0.0, blend=0.05, window=None):
        self.sigma, self.blend, self.window = sigma, blend, window

    def fit(self, cubes, targets):
        self.base = F.labels(cubes, targets).mean()
        return self

    def predict(self, cubes, targets):
        occ = F.occurrence(cubes)
        out = []
        for t in targets:
            history = occ[max(0, t - self.window) if self.window else 0:t]
            rate = smooth_grid(history.mean(axis=0), self.sigma)
            out.append(((1 - self.blend) * rate + self.blend * self.base).ravel())
        return np.concatenate(out)


class Persistence:
    """Calibrated persistence: the rate seen after (no) occurrence last month."""
    def fit(self, cubes, targets):
        occ = F.occurrence(cubes)
        last = np.concatenate([occ[t - 1].ravel() for t in targets])
        y = F.labels(cubes, targets)
        self.after_no, self.after_yes = y[last == 0].mean(), y[last == 1].mean()
        return self

    def predict(self, cubes, targets):
        occ = F.occurrence(cubes)
        return np.concatenate([np.where(occ[t - 1].ravel() > 0, self.after_yes, self.after_no)
                               for t in targets])


class Learned:
    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, cubes, targets):
        self.estimator.fit(F.build(cubes, targets), F.labels(cubes, targets))
        return self

    def predict(self, cubes, targets):
        return self.estimator.predict_proba(F.build(cubes, targets))[:, 1]


def logistic(C=1.0):
    return Learned(make_pipeline(FunctionTransformer(log_counts), StandardScaler(),
                                 LogisticRegression(C=C, max_iter=3000)))


def boosting(max_depth=3, learning_rate=0.03, max_iter=200):
    return Learned(HistGradientBoostingClassifier(
        max_depth=max_depth, learning_rate=learning_rate, max_iter=max_iter,
        min_samples_leaf=200, l2_regularization=1.0, early_stopping=False, random_state=0))


def candidates():
    """name -> (kind, list of (settings, factory))."""
    return {
        "base_rate": ("baseline", [({}, Constant)]),
        "persistence_last_month": ("baseline", [({}, Persistence)]),
        "recent_12_months": ("baseline", [
            (dict(blend=b), lambda b=b: HistoricalRate(blend=b, window=12))
            for b in (0.02, 0.05, 0.1, 0.2, 0.4)]),
        "long_term_rate": ("baseline", [
            (dict(blend=b), lambda b=b: HistoricalRate(blend=b))
            for b in (0.01, 0.02, 0.05, 0.1, 0.2)]),
        "smoothed_long_term_rate": ("baseline", [
            (dict(sigma=s, blend=b), lambda s=s, b=b: HistoricalRate(sigma=s, blend=b))
            for s in (0.3, 0.5, 0.75, 1.0) for b in (0.01, 0.02, 0.05, 0.1)]),
        "logistic_regression": ("model", [
            (dict(C=c), lambda c=c: logistic(c)) for c in (0.01, 0.1, 1.0)]),
        "gradient_boosting": ("model", [
            (dict(max_depth=d, max_iter=n), lambda d=d, n=n: boosting(max_depth=d, max_iter=n))
            for d in (2, 3) for n in (100, 200, 400)]),
    }


def select(cubes, train, validation):
    """Pick each family's settings by validation log loss."""
    y = F.labels(cubes, validation)
    chosen = {}
    for name, (kind, grid) in candidates().items():
        scored = []
        for settings, factory in grid:
            p = factory().fit(cubes, train).predict(cubes, validation)
            scored.append((float(log_loss(y, clip(p), labels=[0, 1])), settings, factory))
        best = min(scored, key=lambda item: item[0])
        chosen[name] = dict(kind=kind, settings=best[1], factory=best[2], validation_log_loss=best[0])
    return chosen
