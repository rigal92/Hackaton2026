"""Fit a conditional logit model to decisions with competing candidates."""

import operator

import numpy as np


def _center(features):
    differences = features - features[0]
    return differences - differences.mean(axis=0)


def _choice_terms(utilities, starts, sizes):
    maxima = np.maximum.reduceat(utilities, starts)
    shifted = utilities - np.repeat(maxima, sizes)
    exp_scores = np.exp(shifted)
    totals = np.add.reduceat(exp_scores, starts)
    return shifted, totals, exp_scores / np.repeat(totals, sizes)


def _fit_weights(features, sizes, selected, regularization):
    """Minimize penalized mean choice log loss with damped Newton steps."""
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    count = len(sizes)
    weights = np.zeros(features.shape[1])
    penalty = regularization * np.eye(len(weights))
    chosen_sum = features[selected].sum(axis=0)

    def objective(weights):
        shifted, totals, probabilities = _choice_terms(features @ weights, starts, sizes)
        loss = np.mean(np.log(totals) - shifted[selected])
        return loss + 0.5 * regularization * (weights @ weights), probabilities

    if not len(weights):
        return weights
    loss, probabilities = objective(weights)
    for _ in range(100):
        weighted = features * probabilities[:, None]
        gradient = (weighted.sum(axis=0) - chosen_sum) / count + regularization * weights
        if np.max(np.abs(gradient)) < 1e-8:
            return weights
        means = np.add.reduceat(weighted, starts, axis=0)
        hessian = (features.T @ weighted - means.T @ means) / count + penalty
        direction = np.linalg.solve(hessian, gradient)
        decrease = gradient @ direction
        for exponent in range(30):
            step = 0.5**exponent
            trial = weights - step * direction
            trial_loss, trial_probabilities = objective(trial)
            if trial_loss <= loss - 1e-4 * step * decrease:
                weights, loss, probabilities = trial, trial_loss, trial_probabilities
                break
        else:
            raise RuntimeError("Choice model line search failed")
    raise RuntimeError("Choice model did not converge")


class ChoiceModel:
    """One linear utility per patch, normalized by a softmax within its choice set.

    Use at most one reduction. PCA keeps enough components to explain the given
    fraction of training variance. Feature selection refits on the original
    features with the largest absolute full-model standardized coefficients.
    """

    def __init__(self, *, regularization=0.1, pca_variance=None, max_features=None):
        if not np.isfinite(regularization) or regularization <= 0:
            raise ValueError("regularization must be finite and positive")
        if pca_variance is not None and not 0 < pca_variance <= 1:
            raise ValueError("pca_variance must be in (0, 1]")
        if max_features is not None:
            max_features = operator.index(max_features)
            if max_features < 1 or pca_variance is not None:
                raise ValueError("max_features must be positive and used without PCA")
        self.regularization = regularization
        self.pca_variance = pca_variance
        self.max_features = max_features

    def fit(self, decisions, feature_names):
        """Learn all scaling, reduction and coefficients from these decisions."""
        names = tuple(feature_names)
        if not names or len(set(names)) != len(names):
            raise ValueError("Provide unique feature names")
        matrices, sizes, selected = [], [], []
        offset = 0
        for decision in decisions:
            matrix = np.asarray(decision.features, dtype=float)
            choice = operator.index(decision.selected)
            if matrix.ndim != 2 or matrix.shape[1] != len(names) or len(matrix) < 2:
                raise ValueError("Each decision needs at least two aligned feature rows")
            if not np.isfinite(matrix).all() or not 0 <= choice < len(matrix):
                raise ValueError("Invalid features or selected candidate")
            matrices.append(_center(matrix))
            sizes.append(len(matrix))
            selected.append(offset + choice)
            offset += len(matrix)
        if not matrices:
            raise ValueError("Provide at least one training decision")

        matrix = np.concatenate(matrices)
        scale = np.sqrt(np.mean(matrix**2, axis=0))
        active = np.flatnonzero(scale > 0)
        scale[scale == 0] = 1.0
        standardized = matrix[:, active] / scale[active]
        sizes, selected = np.array(sizes), np.array(selected)
        basis = np.eye(len(active))
        retained = active
        explained = None

        if self.pca_variance is not None and len(active):
            _, singular_values, vectors = np.linalg.svd(standardized, full_matrices=False)
            variances = singular_values**2
            cumulative = np.cumsum(variances) / variances.sum()
            cumulative[-1] = 1.0
            dimensions = np.searchsorted(cumulative, self.pca_variance) + 1
            explained = cumulative[dimensions - 1]
            basis = vectors[:dimensions].T
            retained = None
        elif self.max_features is not None and self.max_features < len(active):
            initial = _fit_weights(standardized, sizes, selected, self.regularization)
            indices = np.argsort(-np.abs(initial), kind="stable")[: self.max_features]
            basis = basis[:, indices]
            retained = active[indices]

        reduced_weights = _fit_weights(standardized @ basis, sizes, selected, self.regularization)
        coefficients = np.zeros(len(names))
        coefficients[active] = basis @ reduced_weights

        self.feature_names_ = names
        self.scale_ = scale
        self.coef_ = coefficients
        self.n_dimensions_ = basis.shape[1]
        self.retained_features_ = None if retained is None else tuple(names[i] for i in retained)
        self.explained_variance_ = explained
        return self

    def contributions(self, features):
        """Return each feature's additive contribution to within-set utility."""
        if not hasattr(self, "coef_"):
            raise ValueError("Fit the choice model before scoring candidates")
        matrix = np.asarray(features, dtype=float)
        if (
            matrix.ndim != 2 or matrix.shape[1] != len(self.coef_)
            or not len(matrix) or not np.isfinite(matrix).all()
        ):
            raise ValueError("Provide a nonempty finite feature matrix in training column order")
        return (_center(matrix) / self.scale_) * self.coef_

    def utilities(self, features):
        return self.contributions(features).sum(axis=1)

    def predict_proba(self, features):
        scores = self.utilities(features)
        weights = np.exp(scores - scores.max())
        return weights / weights.sum()

    def predict(self, features):
        """Return the index of the highest-utility candidate."""
        return int(np.argmax(self.utilities(features)))
