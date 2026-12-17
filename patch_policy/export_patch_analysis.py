"""Export an AFM contact-sheet PDF with all scan channels on each decision page."""

import argparse
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory

from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure

from export_patch_gallery import draw_patch_grid
from patch_policy import add_patch_traces, load_traces


CHANNEL_NAMES = ("Height", "Amplitude 1", "Amplitude 2", "Phase 1", "Phase 2", "Frequency")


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
