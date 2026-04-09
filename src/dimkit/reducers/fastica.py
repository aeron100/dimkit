"""FastICA reducer — independent component analysis."""
from __future__ import annotations

import time
from typing import Any, Dict, Optional

import numpy as np
from sklearn.decomposition import FastICA

from dimkit.base import BaseReducer


class FastICAReducer(BaseReducer):
    """Dimensionality reduction using Independent Component Analysis (FastICA).

    Finds statistically independent components rather than orthogonal
    components of maximum variance. The primary use-case is **blind source
    separation** (e.g. separating mixed audio signals or EEG channels). For
    general-purpose dimensionality reduction, PCA is usually preferred.

    Parameters
    ----------
    n_components:
        Number of independent components to estimate.
    random_state:
        Seed for initialisation of the unmixing matrix.
    max_iter:
        Maximum iterations for the FastICA algorithm.
    tol:
        Convergence tolerance.
    fun:
        Non-linear function for negentropy approximation.
        ``"logcosh"`` (default), ``"exp"``, or ``"cube"``.
    whiten:
        ``"unit-variance"`` (default), ``"arbitrary-variance"``, or ``False``.

    Attributes
    ----------
    components_ : np.ndarray or None
        Estimated unmixing matrix.
    mixing_ : np.ndarray or None
        Estimated mixing matrix.

    Examples
    --------
    >>> from dimkit import FastICAReducer
    >>> import numpy as np
    >>> X = np.random.default_rng(3).random((200, 8))
    >>> reducer = FastICAReducer(n_components=3)
    >>> X_reduced = reducer.fit_transform(X)
    """

    method_name = "FastICA"
    method_family = "linear"
    linearity = "linear"
    deterministic = False  # random initialisation
    supports_transform = True
    supports_explained_variance = False
    supports_inverse_transform = True
    scalability = "medium"

    def __init__(
        self,
        n_components: int = 2,
        random_state: int = 42,
        max_iter: int = 200,
        tol: float = 1e-4,
        fun: str = "logcosh",
        whiten: str = "unit-variance",
    ) -> None:
        super().__init__(n_components=n_components, random_state=random_state)
        self.max_iter = max_iter
        self.tol = tol
        self.fun = fun
        self.whiten = whiten
        self._model: Optional[FastICA] = None

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> "FastICAReducer":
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

    def inverse_transform(self, X_reduced: np.ndarray) -> np.ndarray:
        self._check_fitted()
        return self._model.inverse_transform(X_reduced)

    # ------------------------------------------------------------------
    # Fitted attributes
    # ------------------------------------------------------------------

    @property
    def components_(self) -> Optional[np.ndarray]:
        return self._model.components_ if self._is_fitted else None

    @property
    def mixing_(self) -> Optional[np.ndarray]:
        return self._model.mixing_ if self._is_fitted else None

    # ------------------------------------------------------------------
    # Parameters
    # ------------------------------------------------------------------

    def get_params(self, deep: bool = True) -> Dict[str, Any]:
        return {
            **super().get_params(),
            "max_iter": self.max_iter,
            "tol": self.tol,
            "fun": self.fun,
            "whiten": self.whiten,
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_model(self) -> FastICA:
        return FastICA(
            n_components=self.n_components,
            random_state=self.random_state,
            max_iter=self.max_iter,
            tol=self.tol,
            fun=self.fun,
            whiten=self.whiten,
        )

    def get_interpretation(self) -> str:
        return (
            "FastICA (Independent Component Analysis)\n"
            "  Linear | Stochastic | Source separation\n\n"
            "  Finds statistically independent sources in the data. Unlike PCA,\n"
            "  components are not required to be orthogonal but are required to\n"
            "  be as non-Gaussian as possible.\n\n"
            "  Best for: blind source separation (EEG, audio mixing), feature\n"
            "             extraction when independence is meaningful.\n"
            "  Avoid when: you just want general dimensionality reduction — PCA\n"
            "               is usually better.\n"
            "  Caution: component ordering and sign are arbitrary; set random_state\n"
            "           for reproducible ordering."
        )
