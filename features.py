"""Amplitude2 descriptors. See feature_definitions.csv for formulas and conventions."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FeatureConfig:
    bounds: tuple[float, float] = (0., 1.)
    bins: int = 32
    radius: int = 2
    edge_threshold: float = 0.05
    sobel_divisor: float = 8.
    padding: str = "symmetric"
    percentile_method: str = "linear"

    def __post_init__(self):
        lo, hi = self.bounds
        if not (np.isfinite([lo, hi, self.edge_threshold, self.sobel_divisor]).all()
                and lo < hi and self.edge_threshold >= 0 and self.sobel_divisor > 0
                and isinstance(self.bins, int) and self.bins >= 2
                and isinstance(self.radius, int) and self.radius >= 0):
            raise ValueError("Invalid feature configuration")


DEFAULT = FeatureConfig()


def _array(patch):
    x = np.asarray(patch, dtype=np.float64)
    if x.ndim != 2 or not x.size or not np.isfinite(x).all():
        raise ValueError("Expected a finite nonempty 2D array")
    return x


def _group(prefix, *values):
    return {f"{prefix}{i:02}": float(v) for i, v in enumerate(values, 1)}


def intensity_features(patch, config=DEFAULT):
    x = _array(patch)
    lo, hi = x.min(), x.max()
    q10, q25, med, q75, q90 = np.percentile(
        x, [10, 25, 50, 75, 90], method=config.percentile_method)
    if lo == hi:
        return _group("A", lo, lo, lo, hi, 0, 0, 0, 0, np.nan, np.nan, lo, hi)
    mean, std = x.mean(), x.std()
    z = (x - mean) / std
    return _group("A", mean, med, lo, hi, std, hi-lo, q75-q25,
                  np.median(abs(x-med)), (z**3).mean(), (z**4).mean()-3, q10, q90)


def _entropy(p):
    return -(p * np.log2(np.where(p > 0, p, 1))).sum(axis=-1)


def information_features(patch, config=DEFAULT):
    x = _array(patch)
    lo, hi = config.bounds
    if x.min() < lo or x.max() > hi:
        raise ValueError("Set shared bounds covering the entire dataset")
    edges = np.linspace(lo, hi, config.bins + 1)
    q = np.searchsorted(edges[1:-1], x, side="right")
    p = np.bincount(q.ravel(), minlength=config.bins) / x.size
    if np.count_nonzero(p) == 1:
        return _group("B", 0, 1, 0, 0, np.nan)

    r = config.radius
    y, u = np.ogrid[-r:r+1, -r:r+1]
    windows = np.lib.stride_tricks.sliding_window_view(
        np.pad(q, r, mode=config.padding), (2*r+1, 2*r+1))
    disk = windows[..., y*y + u*u <= r*r]
    local = _entropy(np.stack([(disk == k).mean(-1) for k in np.flatnonzero(p)], -1))

    # Evaluate splits between occupied levels only, with nonempty classes.
    levels = np.flatnonzero(p)
    weights = p[levels]
    w = weights.cumsum()[:-1]
    moments = (weights * levels).cumsum()
    between = (moments[-1]*w - moments[:-1])**2 / (w*(1-w))
    eta = between.max() / np.var(q)
    return _group("B", _entropy(p), p @ p, local.mean(), local.std(), np.clip(eta, 0, 1))


def spatial_features(patch, config=DEFAULT):
    x = _array(patch)
    # Symmetric padding repeats the boundary pixel. Positive y points down.
    a = np.pad(x, 1, mode=config.padding)
    dx = a[:, 2:] - a[:, :-2]
    dy = a[2:, :] - a[:-2, :]
    gx = (dx[:-2] + 2*dx[1:-1] + dx[2:]) / config.sobel_divisor
    gy = (dy[:, :-2] + 2*dy[:, 1:-1] + dy[:, 2:]) / config.sobel_divisor
    g = np.hypot(gx, gy)
    lap = (a[1:-1, :-2]-x) + (a[1:-1, 2:]-x) + (a[:-2, 1:-1]-x) + (a[2:, 1:-1]-x)
    tv = sum(abs(np.diff(x, axis=i)).sum() for i in (0, 1))
    return _group("C", g.mean(), g.std(), g.max(),
                  np.percentile(g, 95, method=config.percentile_method),
                  abs(gx).mean(), abs(gy).mean(), lap.var(), abs(lap).mean(),
                  tv, (g > config.edge_threshold).mean())


def extract_features(patch, config=DEFAULT):
    """Return all 27 IDs. NaN flags undefined moments or Otsu separability."""
    return {**intensity_features(patch, config), **information_features(patch, config),
            **spatial_features(patch, config)}
