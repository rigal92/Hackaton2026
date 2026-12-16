"""Fit the notebook's preference models using one scan channel at a time."""

from collections import defaultdict
from dataclasses import dataclass, replace

import numpy as np

from .evaluation import evaluate, fit_by_trace
from .features import (
    DEFAULT, DESCRIPTOR_NAMES, PatchFeatures, ScoredDecision, fit_thresholds, morphology_features,
)
from .model import ChoiceModel


@dataclass
class ChannelAnalysis:
    scorer: PatchFeatures
    training: list[ScoredDecision]
    testing: list[ScoredDecision]
    models: dict
    metrics: dict
    predictions: dict
    trace_fits: dict
    trace_reduced_fits: dict


def analyze_channel(
    image, pooled_train, pooled_test, individual_traces, feature_functions, *,
    regularization=0.1, pca_variance=0.9, max_features=5, trace_train_fraction=0.8,
):
    """Fit pooled and chronological per-trace models for a single 2-D channel.

    The input decisions supply candidate origins and window sizes. Image
    intensities are calibrated to [0, 1] using the range of this scan channel.
    """
    image = np.asarray(image)
    if image.ndim != 2 or not image.size or not np.isfinite(image).all():
        raise ValueError("Expected a finite 2-D scan channel")
    low, high = map(float, (image.min(), image.max()))
    image = (image - low) / (high - low) if high > low else np.zeros_like(image, dtype=float)
    if not 0 < trace_train_fraction < 1:
        raise ValueError("trace_train_fraction must be between zero and one")

    pooled_train, pooled_test = list(pooled_train), list(pooled_test)
    individual_traces = list(individual_traces)

    def keys(decision):
        height, width = decision.patches.shape[-2:]
        return [(x, y, height, width) for x, y in decision.position]

    def crop(key):
        x, y, height, width = key
        return image[y : y + height, x : x + width]

    def make_config(training):
        origins = dict.fromkeys(key for decision in training for key in keys(decision))
        patches = [crop(key) for key in origins]
        if not patches:
            raise ValueError("Provide at least one training decision")
        if min(patch.min() for patch in patches) == max(patch.max() for patch in patches):
            # A constant channel has no within-set feature variation to learn.
            return DEFAULT
        return replace(DEFAULT, thresholds=fit_thresholds(patches))

    pooled_config = make_config(pooled_train)
    scorer = PatchFeatures(feature_functions, descriptor_config=pooled_config)
    origins = dict.fromkeys(
        key for decision in pooled_train + pooled_test + individual_traces for key in keys(decision)
    )
    base = dict(zip(origins, scorer.transform(crop(key) for key in origins), strict=True))
    global_columns = {
        name: scorer.names.index(name) for name in DESCRIPTOR_NAMES if name.endswith("_global")
    }
    adjusted = {}

    def score(decisions, config):
        def features_at(key):
            values = base[key]
            if config.thresholds == pooled_config.thresholds:
                return values
            patch = crop(key)
            low, high = config.thresholds
            # Threshold changes only affect global morphology. Cache by the
            # resulting masks so equivalent thresholds share the work.
            cache_key = (key, np.packbits(patch <= low).tobytes(),
                         np.packbits(patch >= high).tobytes())
            if cache_key not in adjusted:
                values = values.copy()
                features = morphology_features(patch, config)
                for name, column in global_columns.items():
                    value = features[name]
                    values[column] = 0.0 if np.isnan(value) else value
                adjusted[cache_key] = values
            return adjusted[cache_key]

        return [
            ScoredDecision(d.trace, d.step, np.stack([features_at(key) for key in keys(d)]), d.selected)
            for d in decisions
        ]

    training, testing = score(pooled_train, pooled_config), score(pooled_test, pooled_config)
    models = {
        "Full": ChoiceModel(regularization=regularization),
        "PCA": ChoiceModel(regularization=regularization, pca_variance=pca_variance),
        "Selected features": ChoiceModel(regularization=regularization, max_features=max_features),
    }
    metrics, predictions = {}, {}
    for name, model in models.items():
        model.fit(training, scorer.names)
        predictions[name], metrics[name] = evaluate(model, testing)

    groups = defaultdict(list)
    for decision in individual_traces:
        groups[decision.trace].append(decision)
    trace_fits, trace_reduced_fits = {}, {}
    options = dict(train_fraction=trace_train_fraction, regularization=regularization)
    for group in groups.values():
        group.sort(key=lambda decision: decision.step)
        split = max(1, int(len(group) * trace_train_fraction))
        scored = score(group, make_config(group[:split]))
        trace_fits.update(fit_by_trace(scored, scorer.names, **options))
        trace_reduced_fits.update(fit_by_trace(scored, scorer.names, max_features=max_features, **options))

    return ChannelAnalysis(scorer, training, testing, models, metrics, predictions,trace_fits, trace_reduced_fits)
