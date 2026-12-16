"""AFM patch features. See feature_definitions.csv for descriptor conventions."""

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace

import numpy as np
from scipy import ndimage as ndi
from skimage.measure import regionprops
from skimage.morphology import h_maxima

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
class FeatureConfig:
    bounds: tuple[float, float] = (0., 1.)
    bins: int = 32
    radius: int = 2
    edge_threshold: float = 0.05
    sobel_divisor: float = 8.
    padding: str = "symmetric"
    percentile_method: str = "linear"
    sigma: float = 1.5
    orientation_bins: int = 18
    energy_rtol: float = 1e-12
    coherence_tol: float = 1e-12
    thresholds: tuple[float, float] = (0.12154031544923782, 0.5147993564605713)
    min_area: int = 3
    center_size: int = 10
    scales: tuple[float, ...] = (0.75, 1., 1.5, 2.)
    epsilon: float = 1e-12
    glcm_levels: int = 16
    hann: bool = True
    band_edges: tuple[float, float] = (0.15, 0.30)
    min_power: float = 1e-24
    min_overlap: float = 0.40
    peak_prominence: float = 0.1
    exclusion_radius: int = 1

    def __post_init__(self):
        lo, hi = self.bounds
        if not (np.isfinite([lo, hi, self.edge_threshold, self.sobel_divisor]).all()
                and lo < hi and self.edge_threshold >= 0 and self.sobel_divisor > 0
                and isinstance(self.bins, int) and self.bins >= 2
                and isinstance(self.radius, int) and self.radius >= 0):
            raise ValueError("Invalid feature configuration")
        if not (np.isfinite(self.sigma) and self.sigma > 0
                and isinstance(self.orientation_bins, int) and self.orientation_bins >= 2
                and 0 <= self.energy_rtol < 1 and 0 <= self.coherence_tol < 1):
            raise ValueError("Invalid structure tensor configuration")
        dark, bright = self.thresholds
        if not (np.isfinite([dark, bright, self.epsilon]).all() and dark < bright
                and self.epsilon > 0 and isinstance(self.min_area, int) and self.min_area > 0
                and isinstance(self.center_size, int) and self.center_size > 0
                and len(self.scales) and all(np.isfinite(s) and s > 0 for s in self.scales)):
            raise ValueError("Invalid morphology configuration")
        f1, f2 = self.band_edges
        if not (isinstance(self.glcm_levels, int) and self.glcm_levels >= 2
                and 0 < f1 < f2 and np.isfinite([f2, self.min_power]).all()
                and self.min_power >= 0 and 0 < self.min_overlap <= 1
                and 0 < self.peak_prominence <= 2
                and isinstance(self.exclusion_radius, int) and self.exclusion_radius >= 0):
            raise ValueError("Invalid texture configuration")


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


def _quantize(x, config):
    lo, hi = config.bounds
    if x.min() < lo or x.max() > hi:
        raise ValueError("Set shared bounds covering the entire dataset")
    edges = np.linspace(lo, hi, config.bins + 1)
    return np.searchsorted(edges[1:-1], x, side="right")


def information_features(patch, config=DEFAULT):
    x = _array(patch)
    q = _quantize(x, config)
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


def _sobel(x, config):
    # Symmetric padding repeats the boundary pixel. Positive y points down.
    a = np.pad(x, 1, mode=config.padding)
    dx = a[:, 2:] - a[:, :-2]
    dy = a[2:, :] - a[:-2, :]
    gx = (dx[:-2] + 2*dx[1:-1] + dx[2:]) / config.sobel_divisor
    gy = (dy[:, :-2] + 2*dy[:, 1:-1] + dy[:, 2:]) / config.sobel_divisor
    return gx, gy, a


def spatial_features(patch, config=DEFAULT):
    x = _array(patch)
    gx, gy, a = _sobel(x, config)
    g = np.hypot(gx, gy)
    lap = (a[1:-1, :-2]-x) + (a[1:-1, 2:]-x) + (a[:-2, 1:-1]-x) + (a[2:, 1:-1]-x)
    tv = sum(abs(np.diff(x, axis=i)).sum() for i in (0, 1))
    return _group("C", g.mean(), g.std(), g.max(),
                  np.percentile(g, 95, method=config.percentile_method),
                  abs(gx).mean(), abs(gy).mean(), lap.var(), abs(lap).mean(),
                  tv, (g > config.edge_threshold).mean())


def _smooth(products, config):
    """Separable Gaussian over the last two axes, truncated at ceil(4 sigma)."""
    r = int(np.ceil(4 * config.sigma))
    k = np.exp(-0.5 * (np.arange(-r, r+1) / config.sigma)**2)
    k /= k.sum()
    for axis in (1, 2):
        pads = [(0, 0)] * 3
        pads[axis] = (r, r)
        padded = np.pad(products, pads, mode=config.padding)
        products = np.lib.stride_tricks.sliding_window_view(padded, len(k), axis=axis) @ k
    return products


def structure_maps(patch, config=DEFAULT):
    """Return local maps and global tensor products.

    x right, y down. Structural angles increase clockwise from horizontal
    in [0, pi). Negating both double-angle components turns normals into
    tangents. Isotropic regions retain coherence but have no direction.
    """
    gx, gy, _ = _sobel(_array(patch), config)
    products = np.stack((gx*gx, gy*gy, gx*gy))
    xx, yy, xy = _smooth(products, config)
    energy = xx + yy
    valid = energy > config.energy_rtol * energy.max()
    coherence = np.full_like(energy, np.nan)
    np.divide(np.hypot(yy-xx, 2*xy), energy, out=coherence, where=valid)
    coherence = np.minimum(coherence, 1.)
    theta = (0.5 * np.arctan2(-2*xy, yy-xx)) % np.pi
    theta = np.where(coherence > config.coherence_tol, theta % np.pi, np.nan)
    return dict(gradient=np.hypot(gx, gy), energy=energy, coherence=coherence,
                orientation=theta, global_products=products.mean(axis=(1, 2)))


def structural_features(patch, config=DEFAULT):
    """D01-D11. Local weights are the smoothed tensor trace."""
    x = _array(patch)
    maps = structure_maps(x, config)
    xx, yy, xy = maps['global_products']
    norm = np.hypot(yy-xx, 2*xy)
    global_c = min(1., norm/(xx+yy)) if xx+yy > 0 else np.nan
    sine = cosine = mean = std = entropy = dispersion = np.nan
    if global_c > config.coherence_tol:
        sine, cosine = -2*xy/norm, (yy-xx)/norm

    c, theta, energy = maps['coherence'], maps['orientation'], maps['energy']
    mask = np.isfinite(c)
    if mask.any():
        mean = np.average(c[mask], weights=energy[mask])
        std = np.sqrt(np.average((c[mask]-mean)**2, weights=energy[mask]))
    mask = np.isfinite(theta)
    if mask.any():
        angles, weights = theta[mask], energy[mask]
        bins = config.orientation_bins
        # Snap roundoff at exact bin edges, including the axial wrap at pi.
        scaled = angles * (bins / np.pi)
        nearest = np.rint(scaled)
        near = abs(scaled-nearest) <= 32*np.finfo(float).eps*bins
        indices = np.floor(np.where(near, nearest, scaled)).astype(int) % bins
        counts = np.bincount(indices, weights=weights, minlength=bins)
        entropy = np.clip(_entropy(counts/counts.sum()) / np.log2(bins), 0, 1)
        dispersion = 1 - min(1., abs(np.average(np.exp(2j*angles), weights=weights)))

    # Center before averaging to avoid spurious variation on constant images.
    centered = x - x.flat[0]
    rows, cols = (centered.mean(axis=i).std() for i in (1, 0))
    ratio = (rows-cols)/(rows+cols) if rows+cols > 0 else np.nan
    return _group("D", global_c, mean, std, entropy, dispersion, sine, cosine,
                  rows, cols, ratio, mean-global_c)


def fit_thresholds(training_patches, percentiles=(20, 80), config=DEFAULT):
    """Fit once per split. Pool each distinct candidate matrix exactly once."""
    unique = np.unique(np.stack([_array(p) for p in training_patches]), axis=0)
    low, high = np.percentile(unique, percentiles, method=config.percentile_method)
    if low >= high:
        raise ValueError("Training percentiles must yield distinct ordered thresholds")
    return float(low), float(high)


def _components(mask, min_area):
    labels, count = ndi.label(mask, structure=np.ones((3, 3)))
    keep = np.bincount(labels.ravel(), minlength=count+1) >= min_area
    keep[0] = False
    return np.where(keep, keep.cumsum(), 0)[labels]


def segmentation_maps(patch, config=DEFAULT):
    """Raw masks and area-filtered labels. One occupied bin gives two empty Otsu masks."""
    x = _array(patch)
    low, high = config.thresholds
    q = _quantize(x, config)
    levels, counts = np.unique(q, return_counts=True)
    if len(levels) == 1:
        dark = bright = np.zeros_like(q, dtype=bool)
    else:
        # Between-class variance up to a common factor. First maximum wins.
        n = counts.cumsum()[:-1].astype(float)
        m = (levels*counts).cumsum()[:-1].astype(float)
        score = (q.size*m - n*q.sum())**2 / (n*(q.size-n))
        dark = q <= levels[np.argmax(score)]
        bright = ~dark
    masks = {'global': (x <= low, x >= high), 'otsu': (dark, bright)}
    return {method: dict(dark=d, bright=b, dark_labels=_components(d, config.min_area),
                         bright_labels=_components(b, config.min_area))
            for method, (d, b) in masks.items()}


def hessian_maps(patch, config=DEFAULT):
    """Pixelwise scale maxima. At equal absolute curvature choose the algebraically larger eigenvalue."""
    x = _array(patch)
    x = x - x.mean()
    valley, ridge = np.zeros_like(x), np.zeros_like(x)
    if np.ptp(x) == 0:
        return valley, ridge
    for s in config.scales:
        yy, xy, xx = (s*s*ndi.gaussian_filter(x, s, order=order, mode='reflect', truncate=4.)
                      for order in [(2, 0), (1, 1), (0, 2)])
        mid = (xx+yy)/2
        radius = np.hypot((xx-yy)/2, xy)
        offset = np.where(mid >= 0, radius, -radius)
        small, large = mid-offset, mid+offset
        factor = 1 - abs(small)/(abs(large)+config.epsilon)
        valley = np.maximum(valley, large*factor)
        ridge = np.maximum(ridge, -large*factor)
    return valley, ridge


def morphology_maps(patch, config=DEFAULT):
    maps = segmentation_maps(patch, config)
    maps['valley'], maps['ridge'] = hessian_maps(patch, config)
    return maps


def _region_values(mask, labels, center):
    regions = regionprops(labels)
    if not regions:
        return mask.mean(), 0, 0, np.nan, np.nan, mask[center].mean(), np.nan
    largest = max(regions, key=lambda r: r.area)
    origin = (np.array(mask.shape)-1)/2
    radius = np.linalg.norm(origin)
    distance = np.linalg.norm(largest.centroid-origin)/radius if radius else np.nan
    eccentricity = largest.eccentricity if largest.area > 1 else np.nan
    return (mask.mean(), len(regions), largest.area/mask.size, eccentricity,
            largest.solidity, mask[center].mean(), distance)


def morphology_features(patch, config=DEFAULT):
    """Return 28 mask-specific and eight shared morphology values."""
    x = _array(patch)
    center = np.zeros_like(x, dtype=bool)
    starts = [max(0, (n-config.center_size)//2) for n in x.shape]
    center[tuple(slice(i, i+config.center_size) for i in starts)] = True
    maps = morphology_maps(x, config)
    result = {}
    for method in ('global', 'otsu'):
        for offset, color in enumerate(('dark', 'bright')):
            data = maps[method]
            values = _region_values(data[color], data[color+'_labels'], center)
            for i, value in zip((1, 3, 5, 7, 9, 13, 15), values):
                result[f'E{i+offset:02}_{method}'] = float(value)
    gradient = np.hypot(*_sobel(x, config)[:2])
    v, r = maps['valley'], maps['ridge']
    delta = x - x.flat[0]
    result.update(E11=delta[center].mean()-delta[~center].mean() if (~center).any() else np.nan,
                  E12=gradient[center].mean()/gradient.mean() if gradient.any() else np.nan,
                  E17=v.max(), E18=v.mean(), E19=r.max(), E20=r.mean(),
                  E21=v[center].mean(), E22=r[center].mean())
    return dict(sorted(result.items()))


def _overlap(x, dy, dx):
    """Matched, non-wrapping source and destination views."""
    h, w = x.shape
    return (x[max(0,-dy):h-max(0,dy), max(0,-dx):w-max(0,dx)],
            x[max(0,dy):h-max(0,-dy), max(0,dx):w-max(0,-dx)])


def glcm_maps(patch, config=DEFAULT):
    """Quantized image and matrices indexed by distance, clockwise direction, i, j.

    Distances count lattice steps. Diagonal displacements have length sqrt(2)*d.
    """
    levels = config.glcm_levels
    q = _quantize(_array(patch), replace(config, bins=levels))
    matrices = np.full((2, 4, levels, levels), np.nan)
    for d in (1, 2):
        for k, (dy, dx) in enumerate([(0,d), (d,d), (d,0), (d,-d)]):
            if abs(dy) >= q.shape[0] or abs(dx) >= q.shape[1]:
                continue
            a, b = _overlap(q, dy, dx)
            counts = np.bincount((levels*a+b).ravel(), minlength=levels**2).reshape(levels, levels)
            matrices[d-1,k] = (counts+counts.T)/(2*a.size)
    return q, matrices


def glcm_features(patch, config=DEFAULT):
    _, p = glcm_maps(patch, config)
    i, j = np.ogrid[:config.glcm_levels, :config.glcm_levels]
    diff = abs(i-j)
    axes = (-2, -1)
    contrast = (p*diff**2).sum(axis=axes)
    mu = (p*i).sum(axis=axes, keepdims=True)
    var = (p*(i-mu)**2).sum(axis=axes)
    cov = (p*(i-mu)*(j-mu)).sum(axis=axes)
    corr = np.divide(cov, var, out=np.full_like(var, np.nan), where=var>0)
    return _group("F", contrast.mean(), (p*diff).sum(axis=axes).mean(),
                  (p/(1+diff**2)).sum(axis=axes).mean(), np.sqrt((p*p).sum(axis=axes)).mean(),
                  np.nanmean(corr) if np.isfinite(corr).any() else np.nan,
                  contrast.std(axis=1).mean())


def power_spectrum(patch, config=DEFAULT):
    """Unshifted non-DC power, fy and fx grids in cycles per pixel."""
    x = _array(patch)
    h, w = x.shape
    centered = x-x.mean() if np.ptp(x) else np.zeros_like(x)
    if config.hann:
        centered *= np.outer(np.hanning(h), np.hanning(w))
    power = abs(np.fft.fft2(centered))**2
    power[0,0] = 0
    fy, fx = np.meshgrid(np.fft.fftfreq(h), np.fft.fftfreq(w), indexing='ij')
    return power, fy, fx


def spectral_features(patch, config=DEFAULT):
    power, fy, fx = power_spectrum(patch, config)
    total = power.sum()
    if total <= config.min_power:
        return {f'F{k:02}': np.nan for k in range(7,16)}
    p = power/total
    radius = np.hypot(fy, fx)
    y, x = np.indices(p.shape)
    h, w = p.shape
    index = y*w+x
    partner = (-y % h)*w+(-x % w)
    pairs = np.where(index < partner, p+p.flat[partner], np.where(index == partner, p, 0))
    dominant = radius[np.isclose(pairs, pairs.max(), rtol=1e-12, atol=0)].min()
    centroid = (p*radius).sum()
    bandwidth = np.sqrt((p*(radius-centroid)**2).sum())
    low, high = config.band_edges
    # Nyquist signs are ambiguous. Average both signs in the mixed moment.
    xy = np.where((abs(fx)==.5) | (abs(fy)==.5), 0., fx*fy)
    xx, yy, cross = ((p*a).sum() for a in (fx*fx, fy*fy, xy))
    anisotropy = np.hypot(xx-yy, 2*cross)/(xx+yy)
    values = [_entropy(p.ravel())/np.log2(p.size-1) if p.size>2 else np.nan,
              dominant, pairs.max(), centroid, bandwidth, p[radius<low].sum(),
              p[(radius>=low)&(radius<high)].sum(), p[radius>=high].sum(),
              min(1., anisotropy)]
    return {f'F{k:02}': float(v) for k,v in enumerate(values,7)}


def _pearson(a, b):
    if not a.size or not np.ptp(a) or not np.ptp(b):
        return np.nan
    u, v = a-a.mean(), b-b.mean()
    return np.clip((u*v).sum()/np.sqrt((u*u).sum()*(v*v).sum()), -1, 1)


def autocorrelation_map(patch, config=DEFAULT):
    """Linear overlap Pearson map and one (dy,dx) per secondary peak pair.

    Round only for plateau detection. Group 8-connected h-maxima, discarding
    the entire central ridge. A plateau needs an interior point with valid
    neighbours. Use its nearest such point and retain one of +/- lag.
    """
    a = _array(patch)
    h,w = a.shape
    origin = np.array([h-1,w-1])
    ac = np.full((2*h-1,2*w-1), np.nan)
    peaks = []
    if not np.ptp(a):
        return ac, peaks
    for dy in range(h):
        for dx in range(1-w if dy else 0,w):
            if (h-dy)*(w-abs(dx)) >= config.min_overlap*a.size:
                val = _pearson(*_overlap(a,dy,dx))
                ac[h-1+dy,w-1+dx] = ac[h-1-dy,w-1-dx] = val
    valid = np.isfinite(ac)
    footprint = ndi.generate_binary_structure(2, 2)
    interior = ndi.binary_erosion(valid, np.ones((3,3), bool))
    surface = np.where(valid, ac.round(12), -2.)
    maxima = h_maxima(surface, config.peak_prominence, footprint=footprint)
    labels, count = ndi.label(maxima & (surface>0), footprint)
    for label in range(1,count+1):
        mask = labels==label
        lags = np.argwhere(mask)-origin
        if np.any(np.max(abs(lags),axis=1)<=config.exclusion_radius):
            continue
        # Merge the full reflected plateau even when it crosses an axis.
        reflected = labels[::-1,::-1][mask][0]
        if reflected < label:
            continue
        lags = np.argwhere((mask | mask[::-1,::-1]) & interior)-origin
        lags = [(int(y),int(x)) for y,x in lags if y>0 or (y==0 and x>0)]
        if lags:
            peaks.append(min(lags, key=lambda t: (t[0]**2+t[1]**2,t)))
    peaks.sort(key=lambda t: (-surface[tuple(origin+t)], np.hypot(*t), t))
    return ac, peaks


def autocorrelation_features(patch, config=DEFAULT):
    x = _array(patch)
    z = x-x.mean()
    h,w = x.shape
    edges = h*(w-1)+w*(h-1)
    products = (z[:,1:]*z[:,:-1]).sum() + (z[1:]*z[:-1]).sum()
    moran = x.size*products/(edges*(z*z).sum()) if edges and np.ptp(x) else np.nan
    ac, peaks = autocorrelation_map(x, config)
    peak = distance = np.nan
    if peaks:
        dy, dx = peaks[0]
        peak, distance = ac[h-1+dy,w-1+dx], np.hypot(dy,dx)
    values = [moran, _pearson(x[:,1:],x[:,:-1]), _pearson(x[1:],x[:-1]),
              peak, distance, len(peaks)]
    return {f'F{k:02}': float(v) for k,v in enumerate(values,16)}


def texture_features(patch, config=DEFAULT):
    return {**glcm_features(patch, config), **spectral_features(patch, config),
            **autocorrelation_features(patch, config)}


def extract_features(patch, config=DEFAULT):
    """Return 95 scalars including both segmentation variants."""
    return {**intensity_features(patch, config), **information_features(patch, config),
            **spatial_features(patch, config), **structural_features(patch, config),
            **morphology_features(patch, config), **texture_features(patch, config)}


DESCRIPTOR_NAMES = (
    *(f"{group}{index:02}" for group, count in (("A", 12), ("B", 5), ("C", 10), ("D", 11))
      for index in range(1, count + 1)),
    *(f"E{index:02}{suffix}" for index in range(1, 23)
      for suffix in (("_global", "_otsu") if index <= 10 or 13 <= index <= 16
                     else ("",))),
    *(f"F{index:02}" for index in range(1, 22)),
)


@dataclass(frozen=True)
class ScoredDecision:
    trace: str
    step: int
    features: np.ndarray
    selected: int


class PatchFeatures:
    """Run scalar patch features and optionally append the Amplitude2 descriptors.

    With a descriptor configuration, undefined descriptor values are encoded
    as zero for model input. The raw extract_features API preserves their NaNs.
    """

    def __init__(
        self, functions: Mapping[str, Feature] | None = None,
        *, descriptor_config: FeatureConfig | None = None,
    ):
        self._functions = dict(DEFAULT_FEATURES if functions is None else functions)
        self._descriptor_config = descriptor_config
        descriptor_names = DESCRIPTOR_NAMES if descriptor_config is not None else ()
        if self._functions.keys() & set(descriptor_names):
            raise ValueError("Scalar feature names must be distinct from descriptor IDs")
        self.names = (*self._functions, *descriptor_names)
        if not self.names:
            raise ValueError("Provide at least one feature function")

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
            if self._descriptor_config is not None:
                descriptors = extract_features(patch, self._descriptor_config)
                values = np.array([descriptors[name] for name in DESCRIPTOR_NAMES])
                if np.isinf(values).any():
                    raise ValueError("Amplitude2 descriptors must be finite or undefined")
                values[np.isnan(values)] = 0.0
                row.extend(values)
            rows.append(row)
        return np.asarray(rows, dtype=float).reshape(-1, len(self.names))

    def score_decisions(self, decisions: Iterable[Decision]) -> list[ScoredDecision]:
        return [
            ScoredDecision(d.trace, d.step, self.transform(d.patches), d.selected)
            for d in decisions
        ]


def calc_features(patch: np.ndarray, functions: dict, suffix:str|None)-> np.ndarray:
    """Return a matrix with one row per patch and one column per feature."""
    patch = np.asarray(patch, dtype=float)
    if patch.ndim != 2 or min(patch.shape) < 2 or not np.isfinite(patch).all():
        raise ValueError("Each patch must be a finite 2-D image of at least 2 × 2 pixels")
    row = {}
    for name, function in functions.items():
        value = np.asarray(function(patch), dtype=float)
        if value.ndim or not np.isfinite(value):
            raise ValueError(f"Feature {name!r} must return one finite number")
        row[name+suffix] = float(value)
    return row