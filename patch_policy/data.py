"""Read candidate sets and their recorded choices."""

import operator
import pickle
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Decision:
    trace: str
    step: int
    patches: np.ndarray
    selected: int
    score: float | None
    position: tuple


def load_traces(paths: Iterable[str | Path]) -> list[Decision]:
    """Load challenge pickles. Only pass trusted files, since pickle executes code."""
    decisions = []
    seen = set()
    for path in map(Path, paths):
        if path.stem in seen:
            raise ValueError(f"Duplicate trace name: {path.stem}")
        seen.add(path.stem)
        with path.open("rb") as stream:
            trace = pickle.load(stream)
        steps = sorted(trace.items()) if isinstance(trace, Mapping) else enumerate(trace)
        for step, record in steps:
            patches = np.asarray(record["patches"], dtype=float)
            selected = operator.index(record["selected_candidate"])
            if (
                patches.ndim != 3
                or len(patches) < 2
                or min(patches.shape[1:]) < 2
                or not np.isfinite(patches).all()
                or not 0 <= selected < len(patches)
            ):
                raise ValueError(f"{path}, step {step}: invalid patches or selection")
            score = record["score"]if "score" in record else None
            decisions.append(Decision(path.stem, step, patches, selected, score, record["position"]))
    if not decisions:
        raise ValueError("No decisions found")
    return decisions
