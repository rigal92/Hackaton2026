"""XGBoost learning to rank for candidate patches grouped by decision."""

import operator

import numpy as np


class XGBoostRanker:
    """Fit pairwise boosted trees with one relevant candidate per decision."""

    def __init__(self, *, n_estimators=60, max_depth=3, learning_rate=0.1, random_state=42):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.random_state = random_state

    def fit(self, decisions, feature_names):
        try:
            from xgboost import XGBRanker
        except ImportError as error:
            raise ImportError("Install the ranking extra with pip install -e '.[ranking]'") from error

        names = tuple(feature_names)
        if not names or len(set(names)) != len(names):
            raise ValueError("Provide unique feature names")
        matrices, labels, sizes = [], [], []
        for decision in decisions:
            matrix = np.asarray(decision.features, dtype=np.float32)
            choice = operator.index(decision.selected)
            if matrix.ndim != 2 or matrix.shape[1] != len(names) or len(matrix) < 2:
                raise ValueError("Each decision needs at least two aligned feature rows")
            if np.isinf(matrix).any() or not 0 <= choice < len(matrix):
                raise ValueError("Invalid features or selected candidate")
            relevance = np.zeros(len(matrix), dtype=np.float32)
            relevance[choice] = 1
            matrices.append(matrix)
            labels.append(relevance)
            sizes.append(len(matrix))
        if not matrices:
            raise ValueError("Provide at least one training decision")

        estimator = XGBRanker(
            objective="rank:pairwise", tree_method="hist", max_bin=64,
            n_estimators=self.n_estimators, max_depth=self.max_depth, learning_rate=self.learning_rate,
            random_state=self.random_state, n_jobs=1,
        )
        estimator.fit(np.concatenate(matrices), np.concatenate(labels), group=sizes)
        self.estimator_ = estimator
        self.feature_names_ = names
        return self

    def utilities(self, features):
        """Return relative relevance scores in candidate order."""
        if not hasattr(self, "estimator_"):
            raise ValueError("Fit the ranker before scoring candidates")
        matrix = np.asarray(features, dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[1] != len(self.feature_names_) or not len(matrix):
            raise ValueError("Provide candidate rows in training column order")
        if np.isinf(matrix).any():
            raise ValueError("Candidate features must not be infinite")
        return self.estimator_.predict(matrix)

    def predict(self, features):
        """Return the index of the highest-scoring candidate."""
        return int(self.utilities(features).argmax())
