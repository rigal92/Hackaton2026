"""Read candidate sets and their recorded choices."""

import hashlib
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


def _patch_key(patch):
    values = np.asarray(patch, dtype="<f8")
    return values.shape, hashlib.sha256(values.tobytes()).digest()


@dataclass(frozen=True)
class Overlap:
    shared_candidate_sets: int
    shared_patch_instances: int
    test_decisions: int
    test_patch_instances: int


def audit_overlap(train: Iterable[Decision], test: Iterable[Decision]) -> Overlap:
    """Count test decisions and patch instances exactly repeated in training.

    Candidate sets are compared regardless of candidate order, retaining duplicates.
    """
    train_patches = set()
    train_sets = set()
    for decision in train:
        keys = tuple(sorted(map(_patch_key, decision.patches)))
        train_patches.update(keys)
        train_sets.add(keys)

    shared_sets = shared_patches = test_decisions = test_patches = 0
    for decision in test:
        keys = tuple(sorted(map(_patch_key, decision.patches)))
        shared_sets += keys in train_sets
        shared_patches += sum(key in train_patches for key in keys)
        test_decisions += 1
        test_patches += len(keys)
    return Overlap(shared_sets, shared_patches, test_decisions, test_patches)
