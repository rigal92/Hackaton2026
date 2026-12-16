"""Decision-level metrics for the choice model and uniform random baseline."""

from dataclasses import dataclass

import numpy as np

from .model import ChoiceModel


@dataclass(frozen=True)
class Prediction:
    trace: str
    step: int
    selected: int
    predicted: int
    candidates: int
    log_loss: float


def evaluate(model, decisions):
    """Return one prediction record per decision and aggregate metrics."""
    predictions = []
    for decision in decisions:
        utilities = model.utilities(decision.features)
        shifted = utilities - utilities.max()
        predictions.append(Prediction(
            trace=decision.trace,
            step=decision.step,
            selected=decision.selected,
            predicted=int(utilities.argmax()),
            candidates=len(utilities),
            log_loss=float(np.log(np.exp(shifted).sum()) - shifted[decision.selected]),
        ))
    if not predictions:
        raise ValueError("Provide at least one test decision")

    counts = np.array([p.candidates for p in predictions])
    correct = sum(p.selected == p.predicted for p in predictions)
    return predictions, {
        "decisions": len(predictions),
        "correct": correct,
        "accuracy": correct / len(predictions),
        "random_accuracy": float(np.mean(1 / counts)),
        "log_loss": float(np.mean([p.log_loss for p in predictions])),
        "random_log_loss": float(np.mean(np.log(counts))),
    }


@dataclass(frozen=True)
class TraceFit:
    model: ChoiceModel
    train_count: int
    predictions: list[Prediction]
    metrics: dict[str, int | float]


def fit_by_trace(decisions, feature_names, *, train_fraction=0.8, **model_options):
    """Fit one choice model per trace and evaluate its later decisions.

    Decisions are sorted by step within each trace. Each split uses only that
    trace's earlier decisions to learn scaling, feature reduction, and weights.
    Additional keyword arguments configure each new ChoiceModel.
    """
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between zero and one")
    feature_names = tuple(feature_names)
    groups = {}
    for decision in decisions:
        groups.setdefault(decision.trace, []).append(decision)
    if not groups:
        raise ValueError("Provide at least one trace")

    results = {}
    for trace, group in sorted(groups.items()):
        group.sort(key=lambda decision: decision.step)
        if len(group) < 2:
            raise ValueError(f"{trace!r} needs at least two decisions")
        split = max(1, int(len(group) * train_fraction))
        model = ChoiceModel(**model_options).fit(group[:split], feature_names)
        predictions, metrics = evaluate(model, group[split:])
        results[trace] = TraceFit(model, split, predictions, metrics)
    return results
