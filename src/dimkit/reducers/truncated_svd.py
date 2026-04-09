"""TruncatedSVD reducer — ideal for sparse high-dimensional data."""
from __future__ import annotations

import time
from typing import Any, Dict, Optional

import numpy as np
from sklearn.decomposition import TruncatedSVD

from dimkit.base import BaseReducer


class TruncatedSVDReducer(BaseReducer):
    """Dimensionality reduction using Truncated Singular Value Decomposition.

    Unlike PCA, TruncatedSVD does **not** center the data, making it suitable
    for sparse matrices (e.g. TF-IDF, bag-of-words) where centering would
    destroy sparsity.  This is the algorithm behind Latent Semantic Analysis
    (LSA).

    Parameters
    ----------
    n_components:
        Number of SVD components to keep.
    random_state:
        Seed for the randomized SVD solver.
    n_iter:
        Number of iterations for randomized SVD. Higher values improve
        accuracy at the cost of speed.
    algorithm:
        ``"randomized"`` (default, fast) or ``"arpack"`` (more accurate).

    Attributes
    ----------
    explained_variance_ratio_ : np.ndarray or None
        Fraction of variance explained by each component.
    components_ : np.ndarray or None
        Right singular vectors, shape ``(n_components, n_features)``.
    singular_values_ : np.ndarray or None
        Corresponding singular values.

    Examples
    --------
    >>> from dimkit import TruncatedSVDReducer
    >>> import numpy as np
    >>> X = np.random.default_rng(1).random((200, 50))
    >>> reducer = TruncatedSVDReducer(n_components=5)
    >>> X_reduced = reducer.fit_transform(X)
    """

    method_name = "TruncatedSVD"
    method_family = "linear"
    linearity = "linear"
    deterministic = True
    supports_transform = True
    supports_explained_variance = True
    supports_inverse_transform = True
    scalability = "high"

    def __init__(
        self,
        n_components: int = 2,
        random_state: int = 42,
        n_iter: int = 5,
        algorithm: str = "randomized",
    ) -> None:
        super().__init__(n_components=n_components, random_state=random_state)
        self.n_iter = n_iter
        self.algorithm = algorithm
        self._model: Optional[TruncatedSVD] = None

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> "TruncatedSVDReducer":
        X = self._validate(X)
        self._model = TruncatedSVD(
            n_components=self.n_components,
            algorithm=self.algorithm,
            n_iter=self.n_iter,
            random_state=self.random_state,
        )
        t0 = time.perf_counter()
        self._model.fit(X)
        self._fit_time_sec = time.perf_counter() - t0
        self._is_fitted = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        self._check_fitted()
        # Skip validate_array here to allow sparse pass-through
        return self._model.transform(X)

    def fit_transform(
        self,
        X: np.ndarray,
        y: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        X = self._validate(X)
        self._model = TruncatedSVD(
            n_components=self.n_components,
            algorithm=self.algorithm,
            n_iter=self.n_iter,
            random_state=self.random_state,
        )
        t0 = time.perf_counter()
        result = self._model.fit_transform(X)
        self._fit_time_sec = time.perf_counter() - t0
        self._is_fitted = True
        return result

    def inverse_transform(self, X_reduced: np.ndarray) -> np.ndarray:
        self._check_fitted()
        return self._model.inverse_transform(X_reduced)

    # ------------------------------------------------------------------
    # Fitted attributes
    # ------------------------------------------------------------------

    @property
    def explained_variance_ratio_(self) -> Optional[np.ndarray]:
        return self._model.explained_variance_ratio_ if self._is_fitted else None

    @property
    def components_(self) -> Optional[np.ndarray]:
        return self._model.components_ if self._is_fitted else None

    @property
    def singular_values_(self) -> Optional[np.ndarray]:
        return self._model.singular_values_ if self._is_fitted else None

    # ------------------------------------------------------------------
    # Parameters
    # ------------------------------------------------------------------

    def get_params(self, deep: bool = True) -> Dict[str, Any]:
        return {
            **super().get_params(),
            "n_iter": self.n_iter,
            "algorithm": self.algorithm,
        }

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def get_evaluation_metrics(
        self,
        X_original: np.ndarray,
        X_reduced: np.ndarray,
    ) -> Dict[str, Any]:
        if not self._is_fitted:
            return {}
        evr = self._model.explained_variance_ratio_
        X_reconstructed = self.inverse_transform(X_reduced)
        mse = float(np.mean((X_original - X_reconstructed) ** 2))
        return {
            "explained_variance_ratio": evr.tolist(),
            "total_explained_variance": float(evr.sum()),
            "reconstruction_mse": mse,
        }

    def get_interpretation(self) -> str:
        return (
            "TruncatedSVD (Latent Semantic Analysis for text/sparse)\n"
            "  Linear | Deterministic | Global variance\n\n"
            "  Like PCA but without mean-centering. Works directly on sparse\n"
            "  matrices without destroying sparsity.\n\n"
            "  Best for: sparse TF-IDF / bag-of-words matrices, very high-\n"
            "             dimensional data.\n"
            "  Avoid when: dense data — use PCA instead.\n"
            "  Caution: components differ from PCA because data is not centered."
        )
