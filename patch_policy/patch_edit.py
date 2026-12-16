"""Locate recorded AFM patches and extract their other image channels."""

import operator
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .data import Decision


def find_patch(patch: np.ndarray, img: np.ndarray) -> tuple[int, int]:
    """Return the top-left (x, y) pixel of a matching window.

    Positive affine changes in intensity are allowed for nonconstant patches
    because the recording can be normalized. Constant patches match by their
    value. When windows tie, return the first match in row-major order.
    """
    patch = np.asarray(patch, dtype=float)
    img = np.asarray(img, dtype=float)
    if patch.ndim != 2 or img.ndim != 2 or not patch.size:
        raise ValueError("Expected a nonempty 2-D patch and a 2-D reference image")
    if any(size > limit for size, limit in zip(patch.shape, img.shape)):
        raise ValueError("Patch is larger than the reference image")
    if not np.isfinite(patch).all() or not np.isfinite(img).all():
        raise ValueError("Match requires finite patch and reference pixels")

    windows = sliding_window_view(img, patch.shape)
    low = np.unravel_index(patch.argmin(), patch.shape)
    high = np.unravel_index(patch.argmax(), patch.shape)
    patch_span = patch[high] - patch[low]
    bases = windows[..., low[0], low[1]]

    if patch_span == 0:
        for y, x in np.argwhere(bases == patch[low]):
            if np.all(windows[y, x] == patch[low]):
                return int(x), int(y)
    else:
        normalized = (patch - patch[low]) / patch_span
        spans = windows[..., high[0], high[1]] - bases
        tolerance = 1e-6
        # A pixel near the middle of the intensity range filters out most origins.
        row, col = np.unravel_index(np.abs(normalized - 0.5).argmin(), patch.shape)
        expected = normalized[row, col] * spans
        observed = windows[..., row, col] - bases
        candidates = (spans > 0) & (np.abs(observed - expected) <= tolerance * spans)
        for y, x in np.argwhere(candidates):
            window = (windows[y, x] - bases[y, x]) / spans[y, x]
            if np.allclose(window, normalized, rtol=0, atol=tolerance):
                return int(x), int(y)

    raise ValueError("Patch has no matching window in the reference image")


@dataclass(frozen=True)
class ChannelDecision:
    trace: str
    step: int
    selected: int
    score: float | None
    position: list[tuple[int, int]]
    patches: np.ndarray


def add_patch_traces(
    img: np.ndarray, trace: Iterable[Decision], ref_channel: int = 2,
) -> list[ChannelDecision]:
    """Expand decisions loaded by load_traces to multichannel candidate patches.

    img uses (channel, y, x) order and must match the patches' orientation.
    Each output position is a candidate's top-left (x, y) pixel. Patches use
    (candidate, channel, y, x) order and retain the original image intensities.
    """
    img = np.asarray(img)
    if img.ndim != 3 or not img.size:
        raise ValueError("img must have shape (channels, height, width)")
    ref_channel = operator.index(ref_channel)
    if not 0 <= ref_channel < img.shape[0]:
        raise ValueError("ref_channel must be a valid channel index")
    reference = np.asarray(img[ref_channel], dtype=float)

    expanded = []
    for decision in trace:
        positions = []
        patches = []
        for index, patch in enumerate(decision.patches):
            try:
                x, y = find_patch(patch, reference)
            except ValueError as error:
                raise ValueError(
                    f"{decision.trace}, step {decision.step}, candidate {index}: {error}"
                ) from error
            height, width = patch.shape
            positions.append((x, y))
            patches.append(img[:, y : y + height, x : x + width])
        expanded.append(ChannelDecision(
            trace=decision.trace,
            step=decision.step,
            selected=decision.selected,
            score=decision.score,
            position=positions,
            patches=np.stack(patches),
        ))
    return expanded


# import matplotlib.pyplot as plt
# from patch_policy import load_traces
# from igor2 import binarywave
# import numpy as np

# ibw = binarywave.load("data/scan_main_0000.ibw")
# wave = ibw["wave"]
# data = np.array(
#     wave["wData"]
# )
# print(data[0])


# img_data = np.moveaxis(data,-1, 0)
# img = img_data[2].T
# img = (img - img.min()) / (img.max() - img.min())

# t = load_traces(["data/gpt_decision_trace_0.pkl"])[0]
# selected = t.patches[t.selected]
# position = t.position

# print(find_patch(selected, img))
# print(position)
