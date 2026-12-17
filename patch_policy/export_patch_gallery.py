"""Export observed AFM patch choices to one contact-sheet PDF."""

import argparse
from itertools import groupby
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from patch_policy import load_traces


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


def draw_decision(ax, decision):
    draw_patch_grid(ax, decision.patches, decision.selected)
    ax.set_title(f"Step {decision.step}   ·   Selected {decision.selected}   ·   Score {decision.score}   ·   Position {decision.position}",
                 fontsize=11, loc="left")


def export_gallery(paths, output):
    decisions = load_traces(paths)
    decisions_per_page = 4
    page_number = 0
    with PdfPages(output, metadata={"Title": "AFM candidate patches and recorded selections"}) as pdf:
        for trace, group in groupby(decisions, key=lambda decision: decision.trace):
            trace_decisions = list(group)
            for start in range(0, len(trace_decisions), decisions_per_page):
                page_number += 1
                page_decisions = trace_decisions[start : start + decisions_per_page]
                fig = Figure(figsize=(12, 10.5))
                axes = fig.subplots(2, 2).flat
                fig.subplots_adjust(left=0.045, right=0.955, bottom=0.07, top=0.875,
                                    wspace=0.16, hspace=0.23)
                fig.text(0.06, 0.954, trace.replace("_", " "), fontsize=19, weight="bold")
                fig.text(0.06, 0.918, "Red rectangle marks the recorded selection",
                         fontsize=10, color="#a51a29")
                fig.text(0.06, 0.035, "Recorded step and candidate indices", fontsize=9)
                fig.text(0.94, 0.035, str(page_number), fontsize=9, ha="right")
                for decision, ax in zip(page_decisions, axes):
                    draw_decision(ax, decision)
                for ax in axes:
                    ax.set_axis_off()
                pdf.savefig(fig, dpi=110)
                fig.clear()
    return page_number, len(decisions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path, nargs="*",
                        help="Trusted trace pickle files. Defaults to all files in data/.")
    parser.add_argument("-o", "--output", type=Path, default=Path("results/patch_gallery.pdf"),
                        help="Output PDF path.")
    args = parser.parse_args()
    paths = args.traces or sorted(Path("data").glob("*_decision_trace_*.pkl"))
    pages, decisions = export_gallery(paths, args.output)
    print(f"Wrote {args.output} with {decisions} decisions over {pages} pages.")


if __name__ == "__main__":
    main()
