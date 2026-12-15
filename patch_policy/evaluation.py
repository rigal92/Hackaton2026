"""Decision-level metrics for the choice model and uniform random baseline."""

from dataclasses import dataclass

import numpy as np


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
