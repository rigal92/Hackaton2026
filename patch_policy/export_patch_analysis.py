"""Export an AFM contact-sheet PDF with all scan channels on each decision page."""

import argparse
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from patch_policy import add_patch_traces, load_traces


CHANNEL_NAMES = ("Height", "Amplitude 1", "Amplitude 2", "Phase 1", "Phase 2", "Frequency")


def draw_patch_grid(ax, patches, selected_candidate, *, interpolation="nearest"):
    _, height, width = patches.shape
    columns = min(5, len(patches))
    rows = (len(patches) + columns - 1) // columns
    horizontal_stride = width + 4
    vertical_stride = height + 8
    sheet = np.ones((rows * vertical_stride, columns * horizontal_stride))
    # Keep one intensity scale across the alternatives in this decision.
    low, high = patches.min(), patches.max()
    normalized = (patches - low) / (high - low) if high > low else np.full_like(patches, 0.5)

    for candidate, patch in enumerate(normalized):
        row, column = divmod(candidate, columns)
        x = column * horizontal_stride + 2
        y = row * vertical_stride + 2
        sheet[y : y + height, x : x + width] = patch
        selected = candidate == selected_candidate
        color = "#c51f30" if selected else "#333333"
        ax.text(x + (width - 1) / 2, y + height + 2.4, str(candidate),
                ha="center", va="center", color=color, fontsize=8,
                fontweight="bold" if selected else "normal")
        if selected:
            ax.add_patch(Rectangle((x - 0.8, y - 0.8), width + 0.6, height + 0.6,
                                   fill=False, edgecolor=color, linewidth=2))

    ax.imshow(sheet, cmap="gray", vmin=0, vmax=1, interpolation=interpolation)
    ax.set_axis_off()


def draw_channel_page(decision, channel_names, page_number):
    columns = min(3, len(channel_names))
    rows = (len(channel_names) + columns - 1) // columns
    fig = Figure(figsize=(4.8 * columns, 4.4 * rows + 1.65))
    axes = fig.subplots(rows, columns, squeeze=False)
    fig.subplots_adjust(left=0.045, right=0.955, bottom=0.07, top=0.86,
                        wspace=0.18, hspace=0.24)

    fig.text(0.055, 0.95, decision.trace.replace("_", " "), fontsize=19, weight="bold")
    origin = decision.position[decision.selected]
    score = "—" if decision.score is None else str(decision.score)
    fig.text(0.055, 0.91, f"Step {decision.step}   ·   Selected {decision.selected}"
             f"   ·   Score {score}   ·   Top-left pixel (x, y) {origin}", fontsize=11)
    fig.text(0.055, 0.03, "Red rectangle marks the selected candidate in each channel",
             fontsize=10, color="#a51a29")
    fig.text(0.945, 0.03, str(page_number), fontsize=9, ha="right")

    for ax in axes.flat:
        ax.set_axis_off()
    for channel, (ax, name) in enumerate(zip(axes.flat, channel_names)):
        draw_patch_grid(ax, decision.patches[:, channel], decision.selected, interpolation="none")
        ax.set_title(name, loc="left", fontsize=12, weight="bold")
    return fig


def export_analysis(paths, output, img, ref_channel=2, channel_names=None):
    """Write all trace decisions to one PDF, with one page per decision."""
    if channel_names is None:
        channel_names = (CHANNEL_NAMES if len(img) == len(CHANNEL_NAMES)
                         else tuple(f"Channel {index}" for index in range(len(img))))
    if len(channel_names) != len(img):
        raise ValueError("Provide one name per image channel")

    decisions = load_traces(paths)
    page_number = 0
    output = Path(output)
    with TemporaryDirectory(dir=output.parent) as temp_dir:
        draft = Path(temp_dir) / output.name
        with PdfPages(draft, metadata={"Title": "AFM patch analysis by channel"}) as pdf:
            for _, trace in groupby(decisions, key=lambda decision: decision.trace):
                for decision in add_patch_traces(img, trace, ref_channel):
                    page_number += 1
                    fig = draw_channel_page(decision, channel_names, page_number)
                    pdf.savefig(fig)
                    fig.clear()
        draft.replace(output)
    return page_number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path, nargs="*",
                        help="Trusted trace pickle files. Defaults to all traces in data/.")
    parser.add_argument("--scan", type=Path, default=Path("data/scan_main_0000.ibw"),
                        help="AFM scan in Igor Binary Wave format.")
    parser.add_argument("--ref-channel", type=int, default=2,
                        help="Zero-based channel index used to match the recorded patches.")
    parser.add_argument("-o", "--output", type=Path, default=Path("results/patch_analysis.pdf"),
                        help="Output PDF path.")
    args = parser.parse_args()

    from igor2 import binarywave

    wave = binarywave.load(str(args.scan))["wave"]["wData"]
    img = wave.transpose(2, 1, 0)
    paths = args.traces or sorted(Path("data").glob("*_decision_trace_*.pkl"))
    pages = export_analysis(paths, args.output, img, args.ref_channel)
    print(f"Wrote {args.output} with {len(img)} channels and {pages} decision pages.")


if __name__ == "__main__":
    main()
