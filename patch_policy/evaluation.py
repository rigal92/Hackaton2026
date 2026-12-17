"""Decision-level metrics for the choice model and uniform random baseline."""

from dataclasses import dataclass
from operator import index

import numpy as np

from .model import ConditionalLogisticRegression
from .ranker import XGBoostRanker


@dataclass(frozen=True)
class Prediction:
    trace: str
    step: int
    selected: int
    predicted: int
    candidates: int
    log_loss: float | None
    pairwise_wins: float | None = None


def evaluate(model, decisions):
    """Return one prediction record per decision and aggregate metrics."""
    predictions = []
    for decision in decisions:
        utilities = model.utilities(decision.features)
        chosen = utilities[decision.selected]
        # Equality includes the chosen patch itself, which is not an alternative.
        pairwise_wins = np.count_nonzero(chosen > utilities) + 0.5 * (
            np.count_nonzero(chosen == utilities) - 1
        )
        log_loss = None
        if not isinstance(model, XGBoostRanker):
            shifted = utilities - utilities.max()
            log_loss = float(np.log(np.exp(shifted).sum()) - shifted[decision.selected])
        predictions.append(Prediction(
            trace=decision.trace,
            step=decision.step,
            selected=decision.selected,
            predicted=int(utilities.argmax()),
            candidates=len(utilities),
            log_loss=log_loss,
            pairwise_wins=pairwise_wins,
        ))
    return predictions, _prediction_metrics(predictions)


def _prediction_metrics(predictions):
    if not predictions:
        raise ValueError("Provide at least one test decision")
    counts = np.array([p.candidates for p in predictions])
    correct = sum(p.selected == p.predicted for p in predictions)
    metrics = {
        "decisions": len(predictions),
        "correct": correct,
        "accuracy": correct / len(predictions),
        "random_accuracy": float(np.mean(1 / counts)),
    }
    pairs = int(np.sum(counts - 1))
    if pairs and all(p.pairwise_wins is not None for p in predictions):
        metrics["pairwise_accuracy"] = sum(p.pairwise_wins for p in predictions) / pairs
    if predictions[0].log_loss is not None:
        metrics["log_loss"] = float(np.mean([p.log_loss for p in predictions]))
        metrics["random_log_loss"] = float(np.mean(np.log(counts)))
    return metrics


@dataclass(frozen=True)
class TraceFit:
    model: ConditionalLogisticRegression | XGBoostRanker
    train_count: int
    predictions: list[Prediction]
    metrics: dict[str, int | float]


def _grouped_traces(decisions):
    groups = {}
    for decision in decisions:
        groups.setdefault(decision.trace, []).append(decision)
    if not groups:
        raise ValueError("Provide at least one trace")

    for trace, group in sorted(groups.items()):
        group.sort(key=lambda decision: decision.step)
        yield trace, group


def _trace_splits(decisions, train_fraction):
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between zero and one")
    for trace, group in _grouped_traces(decisions):
        if len(group) < 2:
            raise ValueError(f"{trace!r} needs at least two decisions")
        split = max(1, int(len(group) * train_fraction))
        yield trace, group[:split], group[split:]


def fit_by_trace(
    decisions, feature_names, *, train_fraction=0.8, model_factory=ConditionalLogisticRegression,
    **model_options,
):
    """Fit one model per trace on earlier decisions and evaluate later decisions."""
    feature_names = tuple(feature_names)
    results = {}
    for trace, training, testing in _trace_splits(decisions, train_fraction):
        model = model_factory(**model_options).fit(training, feature_names)
        predictions, metrics = evaluate(model, testing)
        results[trace] = TraceFit(model, len(training), predictions, metrics)
    return results


def evaluate_pca_by_trace(
    decisions, feature_names, component_counts, *, train_fraction=0.8, regularization=0.1,
):
    """Return held-out metrics by trace and PCA size on the chronological split."""
    feature_names, component_counts = tuple(feature_names), tuple(component_counts)
    results = {}
    for trace, training, testing in _trace_splits(decisions, train_fraction):
        models = ConditionalLogisticRegression.fit_pca_path(
            training, feature_names, component_counts, regularization=regularization,
        )
        results[trace] = {count: evaluate(model, testing)[1] for count, model in models.items()}
    return results


@dataclass(frozen=True)
class CrossValidationResult:
    folds: list[TraceFit]
    metrics: dict[str, int | float]


def cross_validate_by_trace(
    decisions, feature_names, *, n_splits=5, model_factory=ConditionalLogisticRegression,
    **model_options,
):
    """Test each trace on contiguous blocks of steps, fitting on the other blocks."""
    n_splits = index(n_splits)
    if n_splits < 2:
        raise ValueError("n_splits must be at least two")
    feature_names = tuple(feature_names)
    results = {}
    for trace, group in _grouped_traces(decisions):
        if len(group) < n_splits:
            raise ValueError(f"{trace!r} needs at least {n_splits} decisions")
        if len({decision.step for decision in group}) != len(group):
            raise ValueError(f"{trace!r} must have one decision per step")

        size, remainder = divmod(len(group), n_splits)
        folds, predictions = [], []
        start = 0
        for fold in range(n_splits):
            stop = start + size + (fold < remainder)
            training = group[:start] + group[stop:]
            model = model_factory(**model_options).fit(training, feature_names)
            fold_predictions, metrics = evaluate(model, group[start:stop])
            folds.append(TraceFit(model, len(training), fold_predictions, metrics))
            predictions.extend(fold_predictions)
            start = stop
        results[trace] = CrossValidationResult(folds, _prediction_metrics(predictions))
    return results
