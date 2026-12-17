"""Fit two choice models per trace and report their held-out performance."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure

from patch_policy import fit_by_trace, load_traces
from patch_policy.features import ScoredDecision


MODEL_NAMES = ("Full", "PCA")
MODEL_COLORS = ("#233b61", "#217a74")


def table_trace_name(stem):
    return stem.replace("gpt_decision_trace", "gpt").replace("simulated_decision_trace", "sim")


def fit_feature_table(df, traces):
    """Fit full and PCA models from a table indexed by (trace, step, patch)."""
    labels = {(table_trace_name(d.trace), d.step): d for d in traces}
    decisions = []
    for (trace, step), group in df.sort_index().groupby(level=["trace", "step"]):
        decision = labels.get((trace, step))
        if decision is None:
            raise ValueError(f"No recorded selection for {trace}, step {step}")
        candidates = group.index.get_level_values("patch").to_numpy()
        if not np.array_equal(candidates, np.arange(len(decision.patches))):
            raise ValueError(f"Incomplete or duplicate candidate indices for {trace}, step {step}")
        # Match the feature scorer's convention for undefined descriptors.
        values = group.fillna(0).to_numpy(dtype=float)
        decisions.append(ScoredDecision(trace, step, values, decision.selected))

    return {
        "Full": fit_by_trace(decisions, df.columns, train_fraction=0.8, regularization=0.1),
        "PCA": fit_by_trace(decisions, df.columns, train_fraction=0.8,
                            regularization=0.1, pca_variance=0.9),
    }


def write_report(output, fits, feature_count):
    traces = list(fits["Full"])
    overview = Figure(figsize=(10.5, 8 + 0.4 * max(0, len(traces) - 2)))
    overview.text(0.08, 0.94, "Predicting patch choices by trace", fontsize=24, weight="bold")
    overview.text(0.08, 0.895, f"{feature_count} input features per candidate · {len(traces)} traces",
                  fontsize=12, color="#486078")

    ax = overview.add_axes((0.12, 0.52, 0.78, 0.29))
    positions = np.arange(len(traces))
    baseline = [fits["Full"][trace].metrics["random_accuracy"] for trace in traces]
    for offset, name, color in zip((-0.19, 0.19), MODEL_NAMES, MODEL_COLORS):
        accuracies = [fits[name][trace].metrics["accuracy"] for trace in traces]
        bars = ax.bar(positions + offset, accuracies, width=0.35, label=name, color=color)
        ax.bar_label(bars, labels=[f"{value:.0%}" for value in accuracies], padding=3)
    ax.scatter(positions, baseline, marker="_", s=180, color="#a43d27", label="Uniform baseline")
    ax.set_ylim(0, min(1.12, max(ax.get_ylim()[1] * 1.15, 0.15)))
    ax.set_xticks(positions, traces)
    ticks = ax.get_yticks()
    ax.set_yticks(ticks[ticks <= 1], labels=[f"{tick:.0%}" for tick in ticks if tick <= 1])
    ax.set_ylabel("Held-out top-1 accuracy")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.23), ncol=3, frameon=False)

    rows = []
    for trace in traces:
        for name in MODEL_NAMES:
            result = fits[name][trace]
            metrics = result.metrics
            variance = result.model.explained_variance_
            rows.append([
                trace, name, f"{result.train_count} / {metrics['decisions']}",
                result.model.n_dimensions_, f"{variance:.1%}" if variance is not None else "—",
                f"{metrics['correct']}/{metrics['decisions']}", f"{metrics['log_loss']:.3f}",
                f"{metrics['random_log_loss']:.3f}",
            ])
    tab = overview.add_axes((0.08, 0.19, 0.84, 0.25))
    tab.set_axis_off()
    table = tab.table(cellText=rows, colLabels=[
        "Trace", "Model", "Train / test", "Dimensions", "PCA variance",
        "Correct", "Log loss", "Uniform loss",
    ], cellLoc="center", bbox=(0, 0.15 if len(traces) <= 2 else 0, 1, 0.85 if len(traces) <= 2 else 1))
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    for (row, _), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor("#233b61" if row == 0 else ("#eaf0f5" if row % 2 else "#f5f8fa"))
        if row == 0:
            cell.set_text_props(color="white", weight="bold")

    overview.text(0.08, 0.115, "Chronological split per trace · first 80% train, last 20% test", fontsize=11)
    overview.text(0.08, 0.079, "Each model predicts one candidate per step using features from all six channels.",
                  fontsize=10)
    overview.text(0.08, 0.046, "L2 penalty 0.1. Training-only scaling and PCA (90% variance). "
                  "Undefined descriptors are zero.",
                  fontsize=10)

    with PdfPages(output, metadata={"Title": "AFM patch choice models by trace"}) as pdf:
        pdf.savefig(overview)
        for trace in traces:
            fig = Figure(figsize=(10.5, 5), layout="constrained")
            axes = fig.subplots(1, 2)
            fig.suptitle(f"{trace} · Largest fitted feature weights", fontsize=18, weight="bold")
            for ax, name, color in zip(axes, MODEL_NAMES, MODEL_COLORS):
                model = fits[name][trace].model
                indices = np.argsort(np.abs(model.coef_), kind="stable")[-5:]
                ax.barh([model.feature_names_[i] for i in indices], model.coef_[indices], color=color)
                ax.axvline(0, color="#384757", linewidth=0.8)
                ax.set_title(name)
                ax.set_xlabel("Standardized feature weight")
                ax.spines[["top", "right"]].set_visible(False)
            fig.supxlabel("PCA weights are projected back into the original features. "
                          "Signs show the fitted direction of preference.", fontsize=10)
            pdf.savefig(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, default=Path("results/feature_table.csv"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("results/feature_table_model_report.pdf"))
    args = parser.parse_args()
    df = pd.read_csv(args.table, index_col=["trace", "step", "patch"])
    trace_names = set(df.index.get_level_values("trace"))
    paths = sorted(path for path in args.data_dir.glob("*_decision_trace_*.pkl")
                   if table_trace_name(path.stem) in trace_names)
    print(paths)
    fits = fit_feature_table(df, load_traces(paths))
    write_report(args.output, fits, len(df.columns))
    for name in MODEL_NAMES:
        for trace, result in fits[name].items():
            print(f"{trace} {name}: {result.metrics}, dimensions={result.model.n_dimensions_}")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
