"""PHATE reducer — Potential of Heat-diffusion for Affinity-based Trajectory Embedding.

Requires optional dependency: ``pip install dimkit[phate]``
"""
from __future__ import annotations

import time
from typing import Any, Dict, Optional

import numpy as np

from dimkit.base import BaseReducer
from dimkit.exceptions import TransformNotSupportedError
from dimkit.utils.validation import check_optional_dependency


class PHATEReducer(BaseReducer):
    """Dimensionality reduction using PHATE.

    PHATE is designed for visualising **biological trajectory data** (e.g.
    single-cell RNA-seq, developmental time series). It uses a diffusion
    operator to capture multiscale geometry and then embeds the data using
    potential distances.

    Requires ``phate``. Install with::

        pip install dimkit[phate]

    .. warning::
        ``transform()`` on new data is **not supported** in the standard
        PHATE implementation. Use ``fit_transform()`` on the complete dataset.

    Parameters
    ----------
    n_components:
        Number of embedding dimensions (typically 2 or 3).
    random_state:
        Seed for reproducibility.
    knn:
        Number of nearest neighbours for the graph. Controls how local the
        diffusion geometry is.
    decay:
        Sets the rate of decay of the kernel bandwidth. Higher values give
        a kernel with a shorter effective reach.
    t:
        Number of diffusion steps. ``"auto"`` picks the value automatically.
    gamma:
        Informational distance normalisation. ``1`` = standard PHATE,
        ``-1`` = log-normalised (closer to diffusion maps).
    n_pca:
        Number of PCA components to use as an initial dimensionality
        reduction before constructing the graph. Speeds up computation.

    Examples
    --------
    >>> from dimkit.reducers.phate import PHATEReducer
    >>> import numpy as np
    >>> X = np.random.default_rng(0).random((200, 50))
    >>> reducer = PHATEReducer(n_components=2, knn=5)
    >>> X_2d = reducer.fit_transform(X)
    """

    method_name = "PHATE"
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
        knn: int = 5,
        decay: int = 40,
        t: Any = "auto",
        gamma: float = 1.0,
        n_pca: int = 100,
        verbose: bool = False,
    ) -> None:
        super().__init__(n_components=n_components, random_state=random_state)
        self.knn = knn
        self.decay = decay
        self.t = t
        self.gamma = gamma
        self.n_pca = n_pca
        self.verbose = verbose
        self._embedding: Optional[np.ndarray] = None

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> "PHATEReducer":
        self.fit_transform(X, y)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        raise TransformNotSupportedError(
            self.method_name,
            hint=(
                "PHATE does not support out-of-sample projection. "
                "Apply fit_transform() to your entire dataset at once."
            ),
        )

    def fit_transform(
        self,
        X: np.ndarray,
        y: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        check_optional_dependency("phate", "phate")
        import phate  # noqa: PLC0415

        X = self._validate(X)
        model = phate.PHATE(
            n_components=self.n_components,
            knn=self.knn,
            decay=self.decay,
            t=self.t,
            gamma=self.gamma,
            n_pca=min(self.n_pca, X.shape[1]),
            random_state=self.random_state,
            verbose=self.verbose,
        )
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
            "knn": self.knn,
            "decay": self.decay,
            "t": self.t,
            "gamma": self.gamma,
            "n_pca": self.n_pca,
            "verbose": self.verbose,
        }

    def get_interpretation(self) -> str:
        return (
            "PHATE (Potential of Heat-diffusion for Affinity-based Trajectory Embedding)\n"
            "  Nonlinear | Stochastic | Biological trajectories\n\n"
            "  Builds a diffusion operator on the data graph, computes potential\n"
            "  distances via von Neumann entropy, and embeds using MDS-style\n"
            "  optimisation. Especially effective for visualising developmental\n"
            "  trajectories and branching structures in biological data.\n\n"
            "  Best for: single-cell RNA-seq, developmental biology, time-series\n"
            "             data with branching trajectories.\n"
            "  Avoid when: data has no trajectory structure; for general\n"
            "               clustering, use UMAP or t-SNE.\n"
            "  Caution: does not support transform() on new data;\n"
            "           requires pip install dimkit[phate]."
        )
