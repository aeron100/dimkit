"""Spectral Embedding reducer."""
from __future__ import annotations

import time
from typing import Any, Dict, Optional

import numpy as np
from sklearn.manifold import SpectralEmbedding

from dimkit.base import BaseReducer
from dimkit.exceptions import TransformNotSupportedError


class SpectralReducer(BaseReducer):
    """Dimensionality reduction using Spectral Embedding.

    Constructs a graph Laplacian from the data's affinity matrix and computes
    the leading eigenvectors for the embedding. Closely related to spectral
    clustering and graph-based methods.

    .. warning::
        ``transform()`` on new data is **not supported**. Use ``fit_transform()``
        on your full dataset.

    Parameters
    ----------
    n_components:
        Number of embedding dimensions.
    random_state:
        Seed for the eigensolver.
    affinity:
        How to construct the affinity matrix:
        ``"nearest_neighbors"`` (default), ``"rbf"``, or ``"precomputed"``.
    n_neighbors:
        Number of neighbours when ``affinity="nearest_neighbors"``.
    gamma:
        Kernel bandwidth when ``affinity="rbf"``.

    Examples
    --------
    >>> from dimkit import SpectralReducer
    >>> import numpy as np
    >>> X = np.random.default_rng(0).random((150, 10))
    >>> reducer = SpectralReducer(n_components=2)
    >>> X_2d = reducer.fit_transform(X)
    """

    method_name = "SpectralEmbedding"
    method_family = "manifold"
    linearity = "nonlinear"
    deterministic = False
    supports_transform = False
    supports_explained_variance = False
    supports_inverse_transform = False
    scalability = "medium"

    def __init__(
        self,
        n_components: int = 2,
        random_state: int = 42,
        affinity: str = "nearest_neighbors",
        n_neighbors: int = 5,
        gamma: Optional[float] = None,
    ) -> None:
        super().__init__(n_components=n_components, random_state=random_state)
        self.affinity = affinity
        self.n_neighbors = n_neighbors
        self.gamma = gamma
        self._embedding: Optional[np.ndarray] = None

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> "SpectralReducer":
        self.fit_transform(X, y)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        raise TransformNotSupportedError(
            self.method_name,
            hint=(
                "SpectralEmbedding does not support projecting new points. "
                "Apply fit_transform() to the entire dataset."
            ),
        )

    def fit_transform(
        self,
        X: np.ndarray,
        y: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        X = self._validate(X)
        kwargs: Dict[str, Any] = dict(
            n_components=self.n_components,
            affinity=self.affinity,
            random_state=self.random_state,
        )
        if self.affinity == "nearest_neighbors":
            kwargs["n_neighbors"] = self.n_neighbors
        if self.affinity == "rbf" and self.gamma is not None:
            kwargs["gamma"] = self.gamma

        model = SpectralEmbedding(**kwargs)
        t0 = time.perf_counter()
        self._embedding = model.fit_transform(X)
        self._fit_time_sec = time.perf_counter() - t0
        self._is_fitted = True
        return self._embedding

    # ------------------------------------------------------------------
    # Parameters
    # ------------------------------------------------------------------

    def get_params(self, deep: bool = True) -> Dict[str, Any]:
        return {
            **super().get_params(),
            "affinity": self.affinity,
            "n_neighbors": self.n_neighbors,
            "gamma": self.gamma,
        }

    def get_interpretation(self) -> str:
        return (
            "SpectralEmbedding\n"
            "  Nonlinear | Stochastic | Graph-based manifold\n\n"
            "  Embeds data using the leading eigenvectors of a graph Laplacian\n"
            "  built from a neighbourhood affinity matrix.\n\n"
            "  Best for: graph-structured data, preprocessing for spectral\n"
            "             clustering.\n"
            "  Avoid when: out-of-sample projection is needed, or data has no\n"
            "               clear neighbourhood structure.\n"
            "  Caution: stochastic — set random_state."
        )
