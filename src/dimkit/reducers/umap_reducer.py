"""UMAP reducer — Uniform Manifold Approximation and Projection.

Requires optional dependency: ``pip install dimkit[umap]``
"""
from __future__ import annotations

import time
from typing import Any, Dict, Optional

import numpy as np

from dimkit.base import BaseReducer
from dimkit.utils.validation import check_optional_dependency


class UMAPReducer(BaseReducer):
    """Dimensionality reduction using UMAP.

    UMAP constructs a topological representation of the high-dimensional
    data and finds a low-dimensional map that preserves that structure.
    It is generally faster than t-SNE for large datasets and supports
    out-of-sample ``transform()``.

    Requires ``umap-learn``. Install with::

        pip install dimkit[umap]

    Parameters
    ----------
    n_components:
        Number of embedding dimensions.
    random_state:
        Seed for reproducibility. Always set this — UMAP is stochastic.
    n_neighbors:
        Controls the balance between local and global structure.
        Smaller values focus on local detail; larger values give a broader
        picture of global structure. Typical range: 5–50.
    min_dist:
        Minimum distance between embedded points. Smaller values produce
        tighter clusters; larger values produce more spread-out embeddings.
        Range: 0.0–1.0.
    metric:
        Distance metric in the high-dimensional space.
    n_epochs:
        Number of training epochs. ``None`` lets UMAP decide automatically.

    Examples
    --------
    >>> from dimkit import UMAPReducer
    >>> import numpy as np
    >>> X = np.random.default_rng(0).random((300, 20))
    >>> reducer = UMAPReducer(n_components=2, n_neighbors=15)
    >>> X_2d = reducer.fit_transform(X)
    >>> X_new_2d = reducer.transform(X[:10])  # out-of-sample supported
    """

    method_name = "UMAP"
    method_family = "manifold"
    linearity = "nonlinear"
    deterministic = False  # stochastic
    supports_transform = True
    supports_explained_variance = False
    supports_inverse_transform = False
    scalability = "high"

    def __init__(
        self,
        n_components: int = 2,
        random_state: int = 42,
        n_neighbors: int = 15,
        min_dist: float = 0.1,
        metric: str = "euclidean",
        n_epochs: Optional[int] = None,
    ) -> None:
        super().__init__(n_components=n_components, random_state=random_state)
        self.n_neighbors = n_neighbors
        self.min_dist = min_dist
        self.metric = metric
        self.n_epochs = n_epochs
        self._model: Optional[object] = None

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> "UMAPReducer":
        check_optional_dependency("umap", "umap")
        import umap  # noqa: PLC0415

        X = self._validate(X)
        self._model = self._build_model(umap)
        t0 = time.perf_counter()
        self._model.fit(X)
        self._fit_time_sec = time.perf_counter() - t0
        self._is_fitted = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        self._check_fitted()
        return self._model.transform(np.asarray(X, dtype=np.float64))

    def fit_transform(
        self,
        X: np.ndarray,
        y: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        check_optional_dependency("umap", "umap")
        import umap  # noqa: PLC0415

        X = self._validate(X)
        self._model = self._build_model(umap)
        t0 = time.perf_counter()
        result = self._model.fit_transform(X)
        self._fit_time_sec = time.perf_counter() - t0
        self._is_fitted = True
        return result

    # ------------------------------------------------------------------
    # Parameters
    # ------------------------------------------------------------------

    def get_params(self, deep: bool = True) -> Dict[str, Any]:
        return {
            **super().get_params(),
            "n_neighbors": self.n_neighbors,
            "min_dist": self.min_dist,
            "metric": self.metric,
            "n_epochs": self.n_epochs,
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_model(self, umap_module: object) -> object:
        return umap_module.UMAP(  # type: ignore[attr-defined]
            n_components=self.n_components,
            n_neighbors=self.n_neighbors,
            min_dist=self.min_dist,
            metric=self.metric,
            n_epochs=self.n_epochs,
            random_state=self.random_state,
        )

    def get_interpretation(self) -> str:
        return (
            "UMAP (Uniform Manifold Approximation and Projection)\n"
            "  Nonlinear | Stochastic | Local + approximate global structure\n\n"
            "  Constructs a fuzzy topological representation of the data and\n"
            "  optimises a low-D layout to match it. Faster than t-SNE and\n"
            "  better at preserving approximate global structure.\n\n"
            "  Best for: scalable visualization, large datasets, when out-of-\n"
            "             sample projection is needed.\n"
            "  Avoid when: strict reproducibility without seeding.\n\n"
            "  Cautions:\n"
            "  - Set random_state for reproducibility.\n"
            "  - n_neighbors controls local/global balance — tune carefully.\n"
            "  - Global distances are more meaningful than t-SNE but still\n"
            "    approximate; do not over-interpret inter-cluster distances."
        )
