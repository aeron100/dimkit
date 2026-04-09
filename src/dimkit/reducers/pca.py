"""PCA reducer — principal component analysis."""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.decomposition import PCA

from dimkit.base import BaseReducer


class PCAReducer(BaseReducer):
    """Dimensionality reduction using Principal Component Analysis.

    Finds orthogonal directions of maximum variance (principal components)
    and projects data onto them. Provides the most interpretable output of
    all reducers — components map back to original feature axes.

    Parameters
    ----------
    n_components:
        Number of principal components to retain.
    random_state:
        Random seed (used only by ``"randomized"`` and ``"arpack"`` solvers).
    whiten:
        Divide each component by its standard deviation, making projections
        isotropic. Useful before k-means or ICA.
    svd_solver:
        ``"auto"`` (default), ``"full"``, ``"arpack"``, or ``"randomized"``.
        ``"randomized"`` is faster for large, high-dimensional datasets.

    Attributes
    ----------
    explained_variance_ratio_ : np.ndarray or None
        Fraction of variance explained by each component (after fitting).
    components_ : np.ndarray or None
        Principal axes in feature space, shape ``(n_components, n_features)``.
    singular_values_ : np.ndarray or None
        Singular values corresponding to each component.

    Examples
    --------
    >>> from dimkit import PCAReducer
    >>> import numpy as np
    >>> X = np.random.default_rng(0).random((100, 10))
    >>> reducer = PCAReducer(n_components=2)
    >>> X_2d = reducer.fit_transform(X)
    >>> print(reducer.explained_variance_ratio_)
    """

    method_name = "PCA"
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
        whiten: bool = False,
        svd_solver: str = "auto",
    ) -> None:
        super().__init__(n_components=n_components, random_state=random_state)
        self.whiten = whiten
        self.svd_solver = svd_solver
        self._model: Optional[PCA] = None

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> "PCAReducer":
        X = self._validate(X)
        self._model = PCA(
            n_components=self.n_components,
            whiten=self.whiten,
            svd_solver=self.svd_solver,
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
        self._model = PCA(
            n_components=self.n_components,
            whiten=self.whiten,
            svd_solver=self.svd_solver,
            random_state=self.random_state,
        )
        t0 = time.perf_counter()
        result = self._model.fit_transform(X)
        self._fit_time_sec = time.perf_counter() - t0
        self._is_fitted = True
        return result

    def inverse_transform(self, X_reduced: np.ndarray) -> np.ndarray:
        """Reconstruct approximate original-space data from the embedding."""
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
            "whiten": self.whiten,
            "svd_solver": self.svd_solver,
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

    # ------------------------------------------------------------------
    # Interpretation
    # ------------------------------------------------------------------

    def get_interpretation(self) -> str:
        evr_str = ""
        if self._is_fitted:
            total = self._model.explained_variance_ratio_.sum()
            evr_str = (
                f"\nFitted result: {self.n_components} components capture "
                f"{total:.1%} of total variance."
            )
        return (
            "PCA (Principal Component Analysis)\n"
            "  Linear | Deterministic | Global variance\n\n"
            "  Finds orthogonal axes of maximum variance. Each principal component\n"
            "  is a linear combination of the original features.\n\n"
            "  Best for: EDA, noise reduction, preprocessing before modeling,\n"
            "             large datasets, interpretable components.\n"
            "  Avoid when: data has nonlinear structure.\n"
            "  Caution: explained variance measures captured linear variance,\n"
            "           not semantic meaning or cluster quality."
            + evr_str
        )
