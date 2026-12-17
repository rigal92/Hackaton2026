"""Fit a conditional logit model to decisions with competing candidates."""

import operator

import numpy as np
from scipy.optimize import minimize
from scipy.stats import rankdata


def _center(features):
    differences = features - features[0]
    return differences - differences.mean(axis=0)


def _feature_ranks(features):
    """Rank candidates within each feature column, averaging ties."""
    return (rankdata(features, method="average", axis=0) - 1) / max(1, len(features) - 1)


def _choice_terms(utilities, starts, sizes):
    maxima = np.maximum.reduceat(utilities, starts)
    shifted = utilities - np.repeat(maxima, sizes)
    exp_scores = np.exp(shifted)
    totals = np.add.reduceat(exp_scores, starts)
    return shifted, totals, exp_scores / np.repeat(totals, sizes)


def _choice_loss(features, weights, starts, sizes, selected):
    shifted, totals, probabilities = _choice_terms(features @ weights, starts, sizes)
    return np.mean(np.log(totals) - shifted[selected]), probabilities


def _fit_weights(features, sizes, selected, regularization):
    """Minimize penalized mean choice log loss with damped Newton steps."""
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    count = len(sizes)
    weights = np.zeros(features.shape[1])
    penalty = regularization * np.eye(len(weights))
    chosen_sum = features[selected].sum(axis=0)

    def objective(weights):
        loss, probabilities = _choice_loss(features, weights, starts, sizes, selected)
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
        # Near the optimum, the predicted gain may be smaller than the loss's
        # floating-point resolution even when the gradient test still fails.
        if 0 <= decrease <= np.spacing(max(1.0, abs(loss))):
            return weights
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


def _fit_lasso_weights(features, sizes, selected, regularization):
    """Fit the L1 penalty using nonnegative positive and negative weights."""
    dimensions = features.shape[1]
    if not dimensions:
        return np.zeros(0)
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    count = len(sizes)
    chosen_mean = features[selected].mean(axis=0)

    def objective(parts):
        weights = parts[:dimensions] - parts[dimensions:]
        loss, probabilities = _choice_loss(features, weights, starts, sizes, selected)
        gradient = features.T @ probabilities / count - chosen_mean
        return (loss + regularization * parts.sum(),
                np.r_[regularization + gradient, regularization - gradient])

    result = minimize(
        objective, np.zeros(2 * dimensions), method="L-BFGS-B", jac=True,
        bounds=[(0, None)] * (2 * dimensions),
        options={"ftol": 1e-13, "gtol": 1e-7, "maxiter": 1000},
    )
    if not result.success:
        raise RuntimeError(f"Lasso choice model did not converge: {result.message}")
    return result.x[:dimensions] - result.x[dimensions:]


def _training_arrays(decisions, feature_names, *, rank_features=False):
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
        if rank_features:
            matrix = _feature_ranks(matrix)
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
    return names, scale, active, standardized, np.array(sizes), np.array(selected)


def _pca(standardized):
    _, singular_values, vectors = np.linalg.svd(standardized, full_matrices=False)
    variances = singular_values**2
    cumulative = np.cumsum(variances) / variances.sum()
    cumulative[-1] = 1.0
    return vectors.T, cumulative


class ConditionalLogisticRegression:
    """Conditional logistic regression with one chosen candidate per decision.

    Each decision is a stratum. The model learns linear utilities by maximizing
    conditional likelihood with an L2 or L1 penalty. Choice probabilities come from a
    softmax over the candidates in that decision.

    Set rank_features to use within-set feature ranks from zero to one.
    Use at most one reduction. PCA keeps a fixed count or enough components
    to explain the given fraction of training variance. Feature selection refits on the original
    features with the largest absolute full-model standardized coefficients.
    """

    def __init__(self, *, regularization=0.1, pca_variance=None, max_features=None,
                 pca_components=None, rank_features=False, penalty="l2"):
        if not np.isfinite(regularization) or regularization <= 0:
            raise ValueError("regularization must be finite and positive")
        if penalty not in {"l1", "l2"}:
            raise ValueError("penalty must be 'l1' or 'l2'")
        if pca_variance is not None and not 0 < pca_variance <= 1:
            raise ValueError("pca_variance must be in (0, 1]")
        if sum(option is not None for option in (pca_variance, pca_components, max_features)) > 1:
            raise ValueError("Use only one dimensionality reduction option")
        if pca_components is not None:
            pca_components = operator.index(pca_components)
            if pca_components < 1:
                raise ValueError("pca_components must be positive")
        if max_features is not None:
            max_features = operator.index(max_features)
            if max_features < 1:
                raise ValueError("max_features must be positive")
        self.regularization = regularization
        self.pca_variance = pca_variance
        self.max_features = max_features
        self.pca_components = pca_components
        self.rank_features = rank_features
        self.penalty = penalty

    def fit(self, decisions, feature_names):
        """Learn all scaling, reduction and coefficients from these decisions."""
        training = _training_arrays(decisions, feature_names, rank_features=self.rank_features)
        _, _, active, standardized, sizes, selected = training
        basis = np.eye(len(active))
        retained = active
        explained = None

        if (self.pca_variance is not None or self.pca_components is not None) and len(active):
            vectors, cumulative = _pca(standardized)
            if self.pca_components is None:
                dimensions = np.searchsorted(cumulative, self.pca_variance) + 1
            else:
                dimensions = min(self.pca_components, vectors.shape[1])
            explained = cumulative[dimensions - 1]
            basis = vectors[:, :dimensions]
            retained = None
        elif self.max_features is not None and self.max_features < len(active):
            initial = _fit_weights(standardized, sizes, selected, self.regularization)
            indices = np.argsort(-np.abs(initial), kind="stable")[: self.max_features]
            basis = basis[:, indices]
            retained = active[indices]

        return self._fit_basis(training, basis, retained, explained)

    @classmethod
    def fit_pca_path(cls, decisions, feature_names, component_counts, *, regularization=0.1):
        """Fit each requested PCA size using a single training decomposition.

        Include the largest available size so the path reaches all components.
        Sizes exceeding the available components are skipped.
        """
        counts = {operator.index(count) for count in component_counts}
        if not counts or min(counts) < 1:
            raise ValueError("Provide positive PCA component counts")
        training = _training_arrays(decisions, feature_names)
        _, _, active, standardized, _, _ = training
        if not len(active):
            return {}
        basis, cumulative = _pca(standardized)
        maximum = basis.shape[1]
        counts = sorted({count for count in counts if count <= maximum} | {maximum})
        return {
            count: cls(regularization=regularization, pca_components=count)._fit_basis(
                training, basis[:, :count], None, cumulative[count - 1]
            )
            for count in counts
        }

    def _fit_basis(self, training, basis, retained, explained):
        names, scale, active, standardized, sizes, selected = training
        penalty = getattr(self, "penalty", "l2")
        fit_weights = _fit_lasso_weights if penalty == "l1" else _fit_weights
        reduced_weights = fit_weights(standardized @ basis, sizes, selected, self.regularization)
        coefficients = np.zeros(len(names))
        coefficients[active] = basis @ reduced_weights
        if penalty == "l1" and retained is not None:
            retained = retained[coefficients[retained] != 0]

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
        if self.rank_features:
            matrix = _feature_ranks(matrix)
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


ChoiceModel = ConditionalLogisticRegression
