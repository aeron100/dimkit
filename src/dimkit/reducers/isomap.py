"""Isomap reducer — isometric mapping via geodesic distances."""
from __future__ import annotations

import time
from typing import Any, Dict, Optional

import numpy as np
from sklearn.manifold import Isomap

from dimkit.base import BaseReducer


class IsomapReducer(BaseReducer):
    """Dimensionality reduction using Isomap.

    Extends MDS by using geodesic distances along the data manifold rather
    than straight-line Euclidean distances. Captures the true geometry of
    curved manifolds that Euclidean metrics distort.

    Parameters
    ----------
    n_components:
        Number of embedding dimensions.
    n_neighbors:
        Number of neighbours for the k-NN graph. Too small → fragmented
        graph; too large → geodesic short-circuiting.
    metric:
        Distance metric for k-NN graph construction.
    path_method:
        Algorithm for shortest-path computation: ``"auto"``, ``"FW"``,
        ``"D"`` (Dijkstra).
    neighbors_algorithm:
        k-NN algorithm: ``"auto"``, ``"brute"``, ``"kd_tree"``,
        ``"ball_tree"``.

    Examples
    --------
    >>> from dimkit import IsomapReducer
    >>> import numpy as np
    >>> X = np.random.default_rng(0).random((200, 10))
    >>> reducer = IsomapReducer(n_components=2, n_neighbors=10)
    >>> X_2d = reducer.fit_transform(X)
    """

    method_name = "Isomap"
    method_family = "manifold"
    linearity = "nonlinear"
    deterministic = True
    supports_transform = True
    supports_explained_variance = False
    supports_inverse_transform = False
    scalability = "medium"

    def __init__(
        self,
        n_components: int = 2,
        random_state: int = 42,
        n_neighbors: int = 5,
        metric: str = "minkowski",
        path_method: str = "auto",
        neighbors_algorithm: str = "auto",
    ) -> None:
        super().__init__(n_components=n_components, random_state=random_state)
        self.n_neighbors = n_neighbors
        self.metric = metric
        self.path_method = path_method
        self.neighbors_algorithm = neighbors_algorithm
        self._model: Optional[Isomap] = None

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> "IsomapReducer":
        X = self._validate(X)
        self._model = self._build_model()
        t0 = time.perf_counter()
        self._model.fit(X)
        self._fit_time_sec = time.perf_counter() - t0
        self._is_fitted = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        self._check_fitted()
        X = self._validate(X)
        return self._model.transform(X)

    def fit_transform(
        self,
        X: np.ndarray,
        y: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        X = self._validate(X)
        self._model = self._build_model()
        t0 = time.perf_counter()
        result = self._model.fit_transform(X)
        self._fit_time_sec = time.perf_counter() - t0
        self._is_fitted = True
        return result

    # ------------------------------------------------------------------
    # Fitted attributes
    # ------------------------------------------------------------------

    @property
    def reconstruction_error_(self) -> Optional[float]:
        """Reconstruction error from sklearn Isomap."""
        return self._model.reconstruction_error() if self._is_fitted else None

    # ------------------------------------------------------------------
    # Parameters
    # ------------------------------------------------------------------

    def get_params(self, deep: bool = True) -> Dict[str, Any]:
        return {
            **super().get_params(),
            "n_neighbors": self.n_neighbors,
            "metric": self.metric,
            "path_method": self.path_method,
            "neighbors_algorithm": self.neighbors_algorithm,
        }

    def get_evaluation_metrics(
        self,
        X_original: np.ndarray,
        X_reduced: np.ndarray,
    ) -> Dict[str, Any]:
        if not self._is_fitted:
            return {}
        return {"reconstruction_error": self.reconstruction_error_}

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _build_model(self) -> Isomap:
        return Isomap(
            n_components=self.n_components,
            n_neighbors=self.n_neighbors,
            metric=self.metric,
            path_method=self.path_method,
            neighbors_algorithm=self.neighbors_algorithm,
        )

    def get_interpretation(self) -> str:
        return (
            "Isomap (Isometric Mapping)\n"
            "  Nonlinear | Deterministic | Manifold geometry\n\n"
            "  Computes geodesic distances along the data manifold (via a k-NN\n"
            "  graph) and applies MDS to the geodesic distance matrix.\n\n"
            "  Best for: data on smooth, well-sampled manifolds (e.g. face\n"
            "             images, pose estimation, Swiss roll).\n"
            "  Avoid when: data is noisy, sparse, or not manifold-structured.\n"
            "  Caution: n_neighbors is critical — too small fragments the graph;\n"
            "           too large short-circuits geodesic paths."
        )
