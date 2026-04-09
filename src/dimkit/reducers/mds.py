"""MDS reducer — multidimensional scaling."""
from __future__ import annotations

import time
from typing import Any, Dict, Optional

import numpy as np
from sklearn.manifold import MDS

from dimkit.base import BaseReducer
from dimkit.exceptions import TransformNotSupportedError


class MDSReducer(BaseReducer):
    """Dimensionality reduction using Multidimensional Scaling.

    Finds a low-dimensional embedding that preserves pairwise distances
    as faithfully as possible. Metric MDS minimises *stress* — the
    difference between original and embedded distances.

    .. warning::
        ``transform()`` on new data is **not supported**. MDS must be
        applied to the complete dataset at once.

    Parameters
    ----------
    n_components:
        Number of embedding dimensions.
    random_state:
        Seed for the SMACOF optimiser (metric MDS) or random initialisation.
    metric:
        If True, use metric MDS (Kruskal's stress). If False, use
        non-metric MDS (ordinal scaling).
    n_init:
        Number of initialisations; the best result is kept.
    max_iter:
        Maximum SMACOF iterations per initialisation.
    dissimilarity:
        ``"euclidean"`` (default) or ``"precomputed"`` (pass a distance
        matrix directly).

    Examples
    --------
    >>> from dimkit import MDSReducer
    >>> import numpy as np
    >>> X = np.random.default_rng(0).random((100, 8))
    >>> reducer = MDSReducer(n_components=2)
    >>> X_2d = reducer.fit_transform(X)
    """

    method_name = "MDS"
    method_family = "manifold"
    linearity = "nonlinear"
    deterministic = False
    supports_transform = False
    supports_explained_variance = False
    supports_inverse_transform = False
    scalability = "low"

    def __init__(
        self,
        n_components: int = 2,
        random_state: int = 42,
        metric: bool = True,
        n_init: int = 4,
        max_iter: int = 300,
        dissimilarity: str = "euclidean",
    ) -> None:
        super().__init__(n_components=n_components, random_state=random_state)
        self.metric = metric
        self.n_init = n_init
        self.max_iter = max_iter
        self.dissimilarity = dissimilarity
        self._embedding: Optional[np.ndarray] = None

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> "MDSReducer":
        self.fit_transform(X, y)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        raise TransformNotSupportedError(
            self.method_name,
            hint="MDS must be applied to the full dataset at once via fit_transform().",
        )

    def fit_transform(
        self,
        X: np.ndarray,
        y: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        X = self._validate(X)
        model = MDS(
            n_components=self.n_components,
            metric=self.metric,
            n_init=self.n_init,
            max_iter=self.max_iter,
            dissimilarity=self.dissimilarity,
            random_state=self.random_state,
            normalized_stress="auto",
        )
        t0 = time.perf_counter()
        self._embedding = model.fit_transform(X)
        self._fit_time_sec = time.perf_counter() - t0
        self._stress = model.stress_
        self._is_fitted = True
        return self._embedding

    # ------------------------------------------------------------------
    # Fitted attributes
    # ------------------------------------------------------------------

    @property
    def stress_(self) -> Optional[float]:
        """Stress (sum of squared distance differences) after fitting."""
        return getattr(self, "_stress", None)

    # ------------------------------------------------------------------
    # Parameters
    # ------------------------------------------------------------------

    def get_params(self, deep: bool = True) -> Dict[str, Any]:
        return {
            **super().get_params(),
            "metric": self.metric,
            "n_init": self.n_init,
            "max_iter": self.max_iter,
            "dissimilarity": self.dissimilarity,
        }

    def get_evaluation_metrics(
        self,
        X_original: np.ndarray,
        X_reduced: np.ndarray,
    ) -> Dict[str, Any]:
        if not self._is_fitted:
            return {}
        return {"stress": self.stress_}

    def get_interpretation(self) -> str:
        return (
            "MDS (Multidimensional Scaling)\n"
            "  Nonlinear | Stochastic | Pairwise distance preservation\n\n"
            "  Places points in a low-D space so that pairwise distances match\n"
            "  the original distances as closely as possible (minimises stress).\n\n"
            "  Best for: when you have a dissimilarity/distance matrix, or want\n"
            "             explicit distance preservation.\n"
            "  Avoid when: n > 5000 (O(n²) memory), or out-of-sample projection\n"
            "               is needed.\n"
            "  Caution: stress score measures fit quality — compare across runs;\n"
            "           stochastic, so set random_state."
        )
