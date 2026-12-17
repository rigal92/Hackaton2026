"""Fit choice models per trace and report their held-out performance."""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from patch_policy import XGBoostRanker, cross_validate_by_trace, fit_by_trace
from patch_policy.evaluation import evaluate_pca_by_trace
from patch_policy.features import ScoredDecision


MODEL_OPTIONS = {
    "Full": {}, "PCA": {"pca_variance": 0.9}, "Rank": {"rank_features": True},
    "Lasso": {"penalty": "l1"},
}
MODEL_NAMES = tuple(MODEL_OPTIONS)
MODEL_COLORS = ("#233b61", "#217a74", "#80539c", "#b46525")
CHANNEL_NAMES = ("Height", "Amplitude 1", "Amplitude 2", "Phase 1", "Phase 2", "Frequency")
PCA_COUNTS = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512)


def fit_feature_table(df, *, component_counts=None, cv_folds=None, xgboost=False):
    """Fit the models from saved features and the selected index per step."""
    if "selected" in df.index.names:
        df = df.reset_index(level="selected")
    if "selected" not in df.columns:
        raise ValueError("The feature table needs a selected column with the chosen patch index")
    feature_names = df.columns.drop("selected")
    decisions = []
    for (trace, step), group in df.sort_index().groupby(level=["trace", "step"]):
        candidates = group.index.get_level_values("patch").to_numpy()
        if not np.array_equal(candidates, np.arange(len(group))):
            raise ValueError(f"Expected consecutive candidate indices for {trace}, step {step}")
        labels = group["selected"].unique()
        if len(labels) != 1 or labels[0] not in candidates:
            raise ValueError(f"Expected one consistent selected patch index for {trace}, step {step}")
        # Match the feature scorer's convention for undefined descriptors.
        values = group[feature_names].fillna(0).to_numpy(dtype=float)
        decisions.append(ScoredDecision(trace, step, values, int(labels[0])))

    fits = {
        name: fit_by_trace(decisions, feature_names, train_fraction=0.8, regularization=0.1,
                           **options)
        for name, options in MODEL_OPTIONS.items()
    }
    if component_counts is not None:
        fits["PCA sweep"] = evaluate_pca_by_trace(
            decisions, feature_names, component_counts, train_fraction=0.8, regularization=0.1,
        )
    if cv_folds is not None:
        fits["Cross-validation"] = {
            name: cross_validate_by_trace(
                decisions, feature_names, n_splits=cv_folds, regularization=0.1, **options,
            )
            for name, options in MODEL_OPTIONS.items()
        }
    if xgboost:
        fits["XGBoost"] = fit_by_trace(decisions, feature_names, model_factory=XGBoostRanker)
        if cv_folds is not None:
            fits["XGBoost cross-validation"] = cross_validate_by_trace(
                decisions, feature_names, n_splits=cv_folds, model_factory=XGBoostRanker,
            )
    return fits


def fit_by_channel(df, *, component_counts=None, cv_folds=None, xgboost=False):
    """Fit the same models using only the feature columns of each channel."""
    groups = {}
    for column in df.columns:
        match = re.search(r"_ch(\d+)$", column)
        if match:
            groups.setdefault(int(match[1]), []).append(column)
    if "selected" in df.columns:
        for columns in groups.values():
            columns.append("selected")
    return {
        CHANNEL_NAMES[channel] if channel < len(CHANNEL_NAMES) else f"Channel {channel}":
        fit_feature_table(df[columns], component_counts=component_counts, cv_folds=cv_folds,
                          xgboost=xgboost)
        for channel, columns in sorted(groups.items())
    }


def draw_accuracy(ax, labels, accuracies, baseline, *, colors=MODEL_COLORS):
    positions = np.arange(len(labels))
    stride = 0.8 / len(accuracies)
    offsets = (np.arange(len(accuracies)) - (len(accuracies) - 1) / 2) * stride
    for offset, (name, values), color in zip(offsets, accuracies.items(), colors):
        bars = ax.bar(positions + offset, values, width=0.9 * stride, label=name, color=color)
        ax.bar_label(bars, labels=[f"{value:.0%}" for value in values], padding=3,
                     fontsize=6 if len(labels) > 7 else 7)
    if np.allclose(baseline, baseline[0]):
        ax.axhline(baseline[0], color="#a43d27", linestyle=":", label="Uniform baseline")
    else:
        ax.scatter(positions, baseline, marker="_", s=180, color="#a43d27", label="Uniform baseline")
    ax.set_ylim(0, min(1.12, max(ax.get_ylim()[1] * 1.15, 0.15)))
    ax.set_xticks(positions, labels)
    ticks = ax.get_yticks()
    ax.set_yticks(ticks[ticks <= 1], labels=[f"{tick:.0%}" for tick in ticks if tick <= 1])
    ax.set_ylabel("Held-out top-1 accuracy")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.23),
              ncol=len(accuracies) + 1, frameon=False)


def draw_table(ax, rows, headers, *, bounds=(0, 0, 1, 1)):
    ax.set_axis_off()
    table = ax.table(cellText=rows, colLabels=headers, cellLoc="center", bbox=bounds)
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    for (row, _), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor("#233b61" if row == 0 else ("#eaf0f5" if row % 2 else "#f5f8fa"))
        if row == 0:
            cell.set_text_props(color="white", weight="bold")


def channel_report(trace, channel_fits):
    names = list(channel_fits)
    results = {name: [channel_fits[channel][name][trace] for channel in names] for name in MODEL_NAMES}
    full = results["Full"]
    fig = Figure(figsize=(12, 8))
    fig.text(0.08, 0.94, f"{trace} · Single-channel models", fontsize=22, weight="bold")
    fig.text(0.08, 0.89, f"{full[0].train_count} training steps · "
             f"{full[0].metrics['decisions']} held-out steps", fontsize=12, color="#486078")
    ax = fig.add_axes((0.12, 0.52, 0.78, 0.28))
    draw_accuracy(
        ax, names,
        {name: [fit.metrics["accuracy"] for fit in group] for name, group in results.items()},
        [fit.metrics["random_accuracy"] for fit in full],
    )
    rows = []
    for i, channel in enumerate(names):
        raw, pca, _, lasso = (results[name][i] for name in MODEL_NAMES)
        variance = pca.model.explained_variance_ or 0
        rows.append([
            channel, *[correct_and_loss(results[name][i]) for name in MODEL_NAMES],
            raw.model.n_dimensions_, f"{pca.model.n_dimensions_} · {variance:.1%}",
            len(lasso.model.retained_features_),
        ])
    draw_table(fig.add_axes((0.08, 0.19, 0.84, 0.24)), rows, [
        "AFM channel", *MODEL_NAMES, "Full dims", "PCA dims · var.", "Lasso kept",
    ])
    fig.text(0.08, 0.115, "Model cells show correct choices and log loss for each channel.", fontsize=11)
    fig.text(0.08, 0.079, "Models use the same chronological split as the combined-channel comparison. "
             "Lower log loss is better.", fontsize=10)
    return fig


def correct_and_loss(result):
    metrics = result.metrics
    return f'{metrics["correct"]}/{metrics["decisions"]} · {metrics["log_loss"]:.3f}'


def pca_report(trace, fits, channel_fits):
    models = {"All channels": fits, **(channel_fits or {})}
    rows = (len(models) + 2) // 2
    fig = Figure(figsize=(10.5, max(4.5, rows * 2.45 + 1.4)), layout="constrained")
    axes = fig.subplots(rows, 2, squeeze=False)
    fig.suptitle(f"{trace} · Held-out accuracy by PCA component count",
                 fontsize=17, weight="bold")
    for ax, (channel, model_fits) in zip(axes.flat, models.items()):
        sweep = model_fits["PCA sweep"][trace]
        full = model_fits["Full"][trace].metrics
        pca = model_fits["PCA"][trace]
        reference = pca.model.n_dimensions_
        ax.set_title(channel, loc="left")
        ax.set_ylim(-0.02, 1.03)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(axis="y", alpha=0.18)
        ax.spines[["top", "right"]].set_visible(False)
        if not sweep:
            ax.text(0.5, 0.5, "No variable features", ha="center", transform=ax.transAxes)
            ax.set_xticks([])
            continue
        accuracy = {count: result["accuracy"] for count, result in sweep.items()}
        accuracy[reference] = pca.metrics["accuracy"]
        counts = sorted(accuracy)
        ax.set_xscale("log", base=2)
        ticks = [count for count in (1, 4, 16, 64, 256) if count < counts[-1] / 1.3]
        ticks.append(counts[-1])
        ax.set_xticks(ticks, ticks)
        ax.plot(counts, [accuracy[count] for count in counts], "o-", color=MODEL_COLORS[1],
                markersize=3, label="PCA")
        ax.scatter(reference, pca.metrics["accuracy"], facecolors="white", s=38,
                   edgecolors=MODEL_COLORS[1], zorder=3, label="90% training variance")
        ax.axhline(full["accuracy"], color=MODEL_COLORS[0], linestyle="--", label="Full model")
        ax.axhline(full["random_accuracy"], color="#a43d27", linestyle=":", label="Uniform baseline")
    unused = list(axes.flat)[len(models):]
    for ax in unused:
        ax.set_axis_off()
    for ax in axes.flat:
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            unused[0].legend(handles, labels, loc="center", ncol=2, frameon=False)
            break
    fig.supxlabel("PCA components (log scale) · same 80/20 split at every count", fontsize=11)
    fig.supylabel("Top-1 accuracy")
    return fig


def cv_overview(cv):
    traces = list(cv["Full"])
    n_splits = len(cv["Full"][traces[0]].folds)
    fig = Figure(figsize=(13, 8 + 0.25 * max(0, len(traces) - 2)))
    fig.text(0.08, 0.94, f"{n_splits}-fold cross-validation by trace", fontsize=24, weight="bold")
    fig.text(0.08, 0.89, "All channels combined · every decision is tested once", fontsize=12,
             color="#486078")
    ax = fig.add_axes((0.12, 0.52, 0.78, 0.29))
    draw_accuracy(
        ax, traces,
        {name: [cv[name][trace].metrics["accuracy"] for trace in traces] for name in MODEL_NAMES},
        [cv["Full"][trace].metrics["random_accuracy"] for trace in traces],
    )
    ax.set_ylabel("Out-of-fold top-1 accuracy")
    table_rows = []
    for trace in traces:
        scores = [cv[name][trace].metrics for name in MODEL_NAMES]
        table_rows.append([trace, scores[0]["decisions"],
                           *[correct_and_loss(cv[name][trace]) for name in MODEL_NAMES]])
    draw_table(fig.add_axes((0.08, 0.18, 0.84, 0.28)), table_rows,
               ["Trace", "Tested steps", *[f"{name} correct · loss" for name in MODEL_NAMES]])
    fig.text(0.08, 0.115, "Each fold holds out a contiguous block of steps and trains on the other blocks.",
             fontsize=11)
    fig.text(0.08, 0.079, "Training folds may include steps after the test block. "
             "The chronological 80/20 results are reported separately.", fontsize=10)
    fig.text(0.08, 0.046, "Accuracy and log loss are aggregated over all out-of-fold predictions.", fontsize=10)
    return fig


def cv_trace_report(trace, cv, channel_fits):
    fig = Figure(figsize=(12, 8))
    fig.text(0.08, 0.94, f"{trace} · Cross-validation folds", fontsize=22, weight="bold")
    fig.text(0.08, 0.89, "Fold accuracy using all channels", fontsize=12, color="#486078")
    full_folds = cv["Full"][trace].folds
    labels = [f"{i} · steps {fold.predictions[0].step}–{fold.predictions[-1].step}"
              for i, fold in enumerate(full_folds, 1)]
    draw_accuracy(
        fig.add_axes((0.12, 0.52, 0.78, 0.28)), labels,
        {name: [fold.metrics["accuracy"] for fold in cv[name][trace].folds] for name in MODEL_NAMES},
        [fold.metrics["random_accuracy"] for fold in full_folds],
    )
    scopes = {"All channels": cv}
    scopes.update({channel: fits["Cross-validation"] for channel, fits in (channel_fits or {}).items()})
    rows = []
    for channel, results in scopes.items():
        scores = [results[name][trace].metrics for name in MODEL_NAMES]
        rows.append([channel, *[f'{m["accuracy"]:.0%} · {m["log_loss"]:.3f}' for m in scores]])
    draw_table(fig.add_axes((0.08, 0.19, 0.84, 0.25)), rows,
               ["Features", *[f"{name} accuracy · loss" for name in MODEL_NAMES]])
    fig.text(0.08, 0.115, "Each channel uses identical fold boundaries. "
             "Scaling, PCA, and weights are fitted within each training fold.", fontsize=10)
    return fig


def xgboost_report(labels, experiments, *, trace=None):
    """Compare XGBoost accuracy across traces or feature sets."""
    holdout = [fits["XGBoost"][name] for name, fits in experiments]
    scores = {"80/20 holdout": [result.metrics["accuracy"] for result in holdout]}
    series = [holdout]
    if "XGBoost cross-validation" in experiments[0][1]:
        cv = [fits["XGBoost cross-validation"][name] for name, fits in experiments]
        scores[f"{len(cv[0].folds)}-fold CV"] = [result.metrics["accuracy"] for result in cv]
        series.append(cv)

    fig = Figure(figsize=(12, 8 + 0.18 * max(0, len(labels) - 6)))
    title = "XGBoost Ranker · All channels combined" if trace is None else f"{trace} · XGBoost Ranker"
    fig.text(0.08, 0.94, title, fontsize=22, weight="bold")
    fig.text(0.08, 0.89, "Pairwise ranking of candidate patches within each decision",
             fontsize=12, color="#486078")
    draw_accuracy(
        fig.add_axes((0.12, 0.52, 0.78, 0.28)), labels, scores,
        [result.metrics["random_accuracy"] for result in holdout],
        colors=("#275678", "#247b70"),
    )
    rows = []
    for label, results in zip(labels, zip(*series)):
        row = [label]
        for result in results:
            m = result.metrics
            row.extend([f'{m["correct"]}/{m["decisions"]} · {m["accuracy"]:.1%}',
                        f'{m["pairwise_accuracy"]:.1%}'])
        rows.append(row)
    headers = [f"{name} · {metric}" for name in scores for metric in ("top-1", "pairwise")]
    draw_table(fig.add_axes((0.08, 0.19, 0.84, 0.25)), rows,
               ["Trace" if trace is None else "Features", *headers])
    fig.text(0.08, 0.115, "Pairwise accuracy compares the recorded choice with each alternative. "
             "Ties count as half a win.", fontsize=11)
    fig.text(0.08, 0.079, "Models fit 60 trees with maximum depth 3 and learning rate 0.1.",
             fontsize=10)
    return fig


def pairwise_report(fits):
    """Compare chosen-versus-alternative accuracy across model families."""
    holdout = {name: fits[name] for name in MODEL_NAMES}
    cv = dict(fits.get("Cross-validation", {}))
    if "XGBoost" in fits:
        holdout["XGBoost"] = fits["XGBoost"]
    if "XGBoost cross-validation" in fits:
        cv["XGBoost"] = fits["XGBoost cross-validation"]

    fig = Figure(figsize=(11, 8.5))
    fig.text(0.08, 0.94, "Pairwise ranking accuracy", fontsize=24, weight="bold")
    fig.text(0.08, 0.89, "All channels combined · recorded choice versus each alternative",
             fontsize=12, color="#486078")
    for models, label, y in [(holdout, "80/20 holdout", 0.51), (cv, "Cross-validation", 0.15)]:
        if not models:
            continue
        traces = list(next(iter(models.values())))
        rows = [[trace, *[f'{results[trace].metrics["pairwise_accuracy"]:.1%}'
                          for results in models.values()]] for trace in traces]
        fig.text(0.08, y + 0.31, label, fontsize=14, weight="bold")
        draw_table(fig.add_axes((0.08, y, 0.84, 0.28)), rows, ["Trace", *models])
    fig.text(0.08, 0.09, "Each comparison earns 1 for a win, 0.5 for a tie, and 0 for a loss. "
             "Random ranking averages 50%.", fontsize=10)
    fig.text(0.08, 0.055, "Cross-validation pools all held-out pairs across folds.", fontsize=10)
    return fig


def write_report(output, fits, feature_count, channel_fits=None):
    traces = list(fits["Full"])
    overview = Figure(figsize=(13, 8 + 0.65 * max(0, len(traces) - 2)))
    overview.text(0.08, 0.94, "Conditional logistic regression by trace", fontsize=24, weight="bold")
    overview.text(0.08, 0.895, f"{feature_count} input features per candidate · {len(traces)} traces",
                  fontsize=12, color="#486078")
    draw_accuracy(
        overview.add_axes((0.12, 0.52, 0.78, 0.29)), traces,
        {name: [fits[name][trace].metrics["accuracy"] for trace in traces] for name in MODEL_NAMES},
        [fits["Full"][trace].metrics["random_accuracy"] for trace in traces],
    )
    rows = []
    for trace in traces:
        full, pca, rank, lasso = (fits[name][trace] for name in MODEL_NAMES)
        variance = pca.model.explained_variance_ or 0
        rows.append([
            trace, f"{full.train_count} / {full.metrics['decisions']}",
            *[correct_and_loss(fits[name][trace]) for name in MODEL_NAMES],
            f"{full.model.n_dimensions_} / {rank.model.n_dimensions_}",
            f"{pca.model.n_dimensions_} · {variance:.1%}", len(lasso.model.retained_features_),
            f"{full.metrics['random_log_loss']:.3f}",
        ])
    draw_table(overview.add_axes((0.08, 0.17, 0.84, 0.30)), rows, [
        "Trace", "Train / test", *MODEL_NAMES,
        "Full/Rank dims", "PCA dims · var.", "Lasso kept", "Uniform loss",
    ], bounds=(0, 0.15, 1, 0.85) if len(traces) <= 2 else (0, 0, 1, 1))

    overview.text(0.08, 0.115, "First 80% train, last 20% test per trace. "
                  "Model cells show correct choices and log loss.", fontsize=11)
    overview.text(0.08, 0.079, "Rank uses feature ranks from 0 to 1 within each candidate set. "
                  "Ties share their average rank.", fontsize=10)
    overview.text(0.08, 0.046, "Penalty strength 0.1. Lasso uses L1 and the other models use L2. "
                  "Scaling and PCA are fitted on training data.",
                  fontsize=10)

    with PdfPages(output, metadata={"Title": "AFM patch choice models by trace"}) as pdf:
        pdf.savefig(overview)
        for trace in traces:
            fig = Figure(figsize=(15, 5), layout="constrained")
            axes = fig.subplots(1, len(MODEL_NAMES))
            fig.suptitle(f"{trace} · Largest fitted feature weights", fontsize=18, weight="bold")
            for ax, name, color in zip(axes, MODEL_NAMES, MODEL_COLORS):
                model = fits[name][trace].model
                nonzero = np.flatnonzero(model.coef_)
                indices = nonzero[np.argsort(np.abs(model.coef_[nonzero]), kind="stable")[-5:]]
                ax.barh([model.feature_names_[i] for i in indices], model.coef_[indices], color=color)
                ax.axvline(0, color="#384757", linewidth=0.8)
                ax.set_title(f"{name} · {len(nonzero)} kept" if name == "Lasso" else name)
                ax.set_xlabel("Standardized feature weight")
                ax.spines[["top", "right"]].set_visible(False)
            fig.supxlabel("PCA weights are projected back into the original features. "
                          "Positive Rank weights favor higher feature ranks.", fontsize=10)
            pdf.savefig(fig)
        if channel_fits:
            for trace in traces:
                pdf.savefig(channel_report(trace, channel_fits))
        if "PCA sweep" in fits:
            for trace in traces:
                pdf.savefig(pca_report(trace, fits, channel_fits))
        if "Cross-validation" in fits:
            cv = fits["Cross-validation"]
            pdf.savefig(cv_overview(cv))
            for trace in traces:
                pdf.savefig(cv_trace_report(trace, cv, channel_fits))
        if "XGBoost" in fits:
            pdf.savefig(xgboost_report(traces, [(trace, fits) for trace in traces]))
            scopes = {"All channels": fits, **{
                channel: results for channel, results in (channel_fits or {}).items() if "XGBoost" in results
            }}
            for trace in traces:
                pdf.savefig(xgboost_report(list(scopes), [(trace, result) for result in scopes.values()],
                                          trace=trace))
        pdf.savefig(pairwise_report(fits))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, default=Path("results/feature_table.csv"))
    parser.add_argument("--output", type=Path, default=Path("results/feature_table_model_report.pdf"))
    parser.add_argument("--xgboost", action="store_true", help="Add XGBoost Ranker comparisons.")
    args = parser.parse_args()
    df = pd.read_csv(args.table, index_col=["trace", "step", "patch"])
    fits = fit_feature_table(df, component_counts=PCA_COUNTS, cv_folds=5, xgboost=args.xgboost)
    channel_fits = fit_by_channel(df, component_counts=PCA_COUNTS, cv_folds=5, xgboost=args.xgboost)
    write_report(args.output, fits, len(df.columns) - 1, channel_fits)
    for name in MODEL_NAMES:
        for trace, result in fits[name].items():
            print(f"{trace} {name}: {result.metrics}, dimensions={result.model.n_dimensions_}")
        for trace, result in fits["Cross-validation"][name].items():
            print(f"{trace} {name} 5-fold: {result.metrics}")
    if args.xgboost:
        for trace, result in fits["XGBoost"].items():
            cv = fits["XGBoost cross-validation"][trace]
            print(f"{trace} XGBoost: holdout={result.metrics['accuracy']:.1%}, "
                  f"5-fold={cv.metrics['accuracy']:.1%}")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
