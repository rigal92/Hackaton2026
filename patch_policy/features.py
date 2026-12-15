"""Scalar image features computed independently for every AFM patch."""

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass

import numpy as np

from .data import Decision


Feature = Callable[[np.ndarray], float]


def intensity_entropy(patch):
    """Shannon entropy in bits using 16 bins over the patch's intensity range."""
    if np.ptp(patch) == 0:
        return 0.0
    counts = np.histogram(patch, bins=16)[0]
    probabilities = counts[counts > 0] / patch.size
    return -np.sum(probabilities * np.log2(probabilities))


def gradient_rms(patch):
    """Root mean square of the gradient magnitude, in intensity per pixel."""
    dy, dx = np.gradient(patch)
    return np.sqrt(np.mean(dx**2 + dy**2))


def gradient_anisotropy(patch):
    """Gradient structure tensor anisotropy, from 0 to 1."""
    dy, dx = np.gradient(patch)
    xx, yy, xy = np.mean(dx**2), np.mean(dy**2), np.mean(dx * dy)
    total = xx + yy
    return np.hypot(xx - yy, 2 * xy) / total if total else 0.0


def curvature_rms(patch):
    """Root mean square response of the five-point Laplacian."""
    padded = np.pad(patch, 1, mode="edge")
    laplacian = (
        padded[:-2, 1:-1] + padded[2:, 1:-1]
        + padded[1:-1, :-2] + padded[1:-1, 2:] - 4 * patch
    )
    return np.sqrt(np.mean(laplacian**2))


def high_frequency_fraction(patch):
    """Fraction of non-DC Fourier power at or above 0.25 cycles per pixel."""
    height, width = patch.shape
    fy = np.fft.fftfreq(height)[:, None]
    fx = np.fft.fftfreq(width)[None, :]
    power = np.abs(np.fft.fft2(patch - patch.mean())) ** 2
    power[0, 0] = 0
    total = power.sum()
    return power[np.hypot(fy, fx) >= 0.25].sum() / total if total else 0.0


def center_mean_offset(patch):
    """Mean intensity of the central half of the patch minus its overall mean."""
    h, w = patch.shape
    return patch[h // 4 : h - h // 4, w // 4 : w - w // 4].mean() - patch.mean()


DEFAULT_FEATURES: dict[str, Feature] = {
    "mean_intensity": np.mean,
    "median_intensity": np.median,
    "intensity_std": np.std,
    "contrast_p90_p10": lambda p: np.diff(np.percentile(p, [10, 90]))[0],
    "bright_fraction": lambda p: np.mean(p > p.mean() + p.std()),
    "dark_fraction": lambda p: np.mean(p < p.mean() - p.std()),
    "intensity_entropy": intensity_entropy,
    "gradient_rms": gradient_rms,
    "gradient_anisotropy": gradient_anisotropy,
    "curvature_rms": curvature_rms,
    "high_frequency_fraction": high_frequency_fraction,
    "center_mean_offset": center_mean_offset,
}


@dataclass(frozen=True)
class ScoredDecision:
    trace: str
    step: int
    features: np.ndarray
    selected: int


class PatchFeatures:
    """Run an ordered mapping of names to scalar functions of a 2-D patch."""

    def __init__(self, functions: Mapping[str, Feature] | None = None):
        self._functions = dict(DEFAULT_FEATURES if functions is None else functions)
        if not self._functions:
            raise ValueError("Provide at least one feature function")
        self.names = tuple(self._functions)

    def transform(self, patches: Iterable[np.ndarray]) -> np.ndarray:
        """Return a matrix with one row per patch and one column per feature."""
        rows = []
        for patch in patches:
            patch = np.asarray(patch, dtype=float)
            if patch.ndim != 2 or min(patch.shape) < 2 or not np.isfinite(patch).all():
                raise ValueError("Each patch must be a finite 2-D image of at least 2 × 2 pixels")
            row = []
            for name, function in self._functions.items():
                value = np.asarray(function(patch), dtype=float)
                if value.ndim or not np.isfinite(value):
                    raise ValueError(f"Feature {name!r} must return one finite number")
                row.append(float(value))
            rows.append(row)
        return np.asarray(rows, dtype=float).reshape(-1, len(self.names))

    def score_decisions(self, decisions: Iterable[Decision]) -> list[ScoredDecision]:
        return [
            ScoredDecision(d.trace, d.step, self.transform(d.patches), d.selected)
            for d in decisions
        ]
