"""FactorAnalysis reducer — latent factor model."""
from __future__ import annotations

import time
from typing import Any, Dict, Optional

import numpy as np
from sklearn.decomposition import FactorAnalysis

from dimkit.base import BaseReducer


class FactorAnalysisReducer(BaseReducer):
    """Dimensionality reduction using Factor Analysis.

    Models observed features as linear combinations of unobserved latent
    factors plus per-feature noise. Unlike PCA, Factor Analysis assumes a
    generative probabilistic model and allows non-uniform noise variance
    across features (heteroscedasticity).

    Parameters
    ----------
    n_components:
        Number of latent factors to estimate.
    random_state:
        Seed for initialisation of the EM algorithm.
    max_iter:
        Maximum number of EM iterations.
    tol:
        Convergence tolerance for the EM algorithm.
    rotation:
        Apply a rotation to the factors for interpretability.
        ``None``, ``"varimax"``, or ``"quartimax"``.

    Examples
    --------
    >>> from dimkit import FactorAnalysisReducer
    >>> import numpy as np
    >>> X = np.random.default_rng(2).random((150, 12))
    >>> reducer = FactorAnalysisReducer(n_components=3)
    >>> X_reduced = reducer.fit_transform(X)
    """

    method_name = "FactorAnalysis"
    method_family = "linear"
    linearity = "linear"
    deterministic = True
    supports_transform = True
    supports_explained_variance = False
    supports_inverse_transform = False
    scalability = "medium"

    def __init__(
        self,
        n_components: int = 2,
        random_state: int = 42,
        max_iter: int = 1000,
        tol: float = 1e-2,
        rotation: Optional[str] = None,
    ) -> None:
        super().__init__(n_components=n_components, random_state=random_state)
        self.max_iter = max_iter
        self.tol = tol
        self.rotation = rotation
        self._model: Optional[FactorAnalysis] = None

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> "FactorAnalysisReducer":
        X = self._validate(X)
        self._model = FactorAnalysis(
            n_components=self.n_components,
            max_iter=self.max_iter,
            tol=self.tol,
            rotation=self.rotation,
            random_state=self.random_state,
        )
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
        self._model = FactorAnalysis(
            n_components=self.n_components,
            max_iter=self.max_iter,
            tol=self.tol,
            rotation=self.rotation,
            random_state=self.random_state,
        )
        t0 = time.perf_counter()
        result = self._model.fit_transform(X)
        self._fit_time_sec = time.perf_counter() - t0
        self._is_fitted = True
        return result

    # ------------------------------------------------------------------
    # Fitted attributes
    # ------------------------------------------------------------------

    @property
    def components_(self) -> Optional[np.ndarray]:
        """Factor loading matrix, shape ``(n_components, n_features)``."""
        return self._model.components_ if self._is_fitted else None

    @property
    def noise_variance_(self) -> Optional[np.ndarray]:
        """Estimated noise variance per feature."""
        return self._model.noise_variance_ if self._is_fitted else None

    # ------------------------------------------------------------------
    # Parameters
    # ------------------------------------------------------------------

    def get_params(self, deep: bool = True) -> Dict[str, Any]:
        return {
            **super().get_params(),
            "max_iter": self.max_iter,
            "tol": self.tol,
            "rotation": self.rotation,
        }

    def get_interpretation(self) -> str:
        return (
            "FactorAnalysis\n"
            "  Linear | Deterministic | Latent factor model\n\n"
            "  Models observed features as linear combinations of hidden factors\n"
            "  plus per-feature noise. Each factor explains a mixture of feature\n"
            "  variance.\n\n"
            "  Best for: survey/psychometric data, when a generative latent model\n"
            "             is conceptually appropriate.\n"
            "  Avoid when: data has no meaningful factor structure.\n"
            "  Caution: different from PCA — factors are not orthogonal by default."
        )
