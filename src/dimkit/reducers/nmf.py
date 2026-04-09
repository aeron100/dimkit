"""NMF reducer — Non-negative Matrix Factorisation."""
from __future__ import annotations

import logging
import time
from typing import Any, Dict, Literal, Optional

import numpy as np
from sklearn.decomposition import NMF

from dimkit.base import BaseReducer
from dimkit.exceptions import ValidationError

logger = logging.getLogger(__name__)

NMFInit = Literal["random", "nndsvd", "nndsvda", "nndsvdar", "custom"]
NMFSolver = Literal["cd", "mu"]


class NMFReducer(BaseReducer):
    """Dimensionality reduction using Non-negative Matrix Factorisation.

    Factorises ``X ≈ W @ H`` where ``W`` (activations) and ``H`` (components)
    are both non-negative. This produces a *parts-based* representation that
    is often more interpretable than PCA because components cannot cancel each
    other out.

    .. warning::
        NMF requires **all input values to be non-negative** (≥ 0). Scaled or
        centred data will violate this. Use raw counts, frequencies, or data
        that is naturally non-negative (e.g. pixel intensities, word counts).

    Parameters
    ----------
    n_components:
        Number of components / latent factors.
    random_state:
        Seed for reproducibility (used by random and nndsvdar initialisations).
    init:
        Initialisation strategy:
        - ``"nndsvd"`` (default) — better for sparseness, deterministic.
        - ``"nndsvda"`` — better when sparseness is not desired.
        - ``"random"`` — random non-negative, stochastic.
    solver:
        ``"cd"`` — coordinate descent (default, fast for sparse data).
        ``"mu"`` — multiplicative update (better for KL/Kullback-Leibler).
    max_iter:
        Maximum number of iterations.
    tol:
        Convergence tolerance.
    l1_ratio:
        Regularisation mix: 0 = L2 only, 1 = L1 only. Between 0 and 1.
    alpha_W:
        Regularisation strength on the ``W`` (activation) matrix.
    alpha_H:
        Regularisation strength on the ``H`` (component) matrix.

    Attributes
    ----------
    components_ : np.ndarray or None
        Factorisation matrix H, shape ``(n_components, n_features)``.
    reconstruction_err_ : float or None
        Frobenius norm of the reconstruction error after fitting.

    Examples
    --------
    >>> from dimkit import NMFReducer
    >>> import numpy as np
    >>> X = np.abs(np.random.default_rng(0).random((100, 20)))  # non-negative
    >>> reducer = NMFReducer(n_components=5)
    >>> X_reduced = reducer.fit_transform(X)
    """

    method_name = "NMF"
    method_family = "linear"
    linearity = "linear"
    deterministic = True          # with nndsvd init
    supports_transform = True
    supports_explained_variance = False
    supports_inverse_transform = True
    scalability = "medium"

    def __init__(
        self,
        n_components: int = 2,
        random_state: int = 42,
        init: NMFInit = "nndsvd",
        solver: NMFSolver = "cd",
        max_iter: int = 200,
        tol: float = 1e-4,
        l1_ratio: float = 0.0,
        alpha_W: float = 0.0,
        alpha_H: float = 0.0,
    ) -> None:
        super().__init__(n_components=n_components, random_state=random_state)
        self.init = init
        self.solver = solver
        self.max_iter = max_iter
        self.tol = tol
        self.l1_ratio = l1_ratio
        self.alpha_W = alpha_W
        self.alpha_H = alpha_H
        self._model: Optional[NMF] = None

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> "NMFReducer":
        X = self._validate_nonneg(X)
        self._model = self._build_model()
        t0 = time.perf_counter()
        self._model.fit(X)
        self._fit_time_sec = time.perf_counter() - t0
        self._is_fitted = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        self._check_fitted()
        X = self._validate_nonneg(X)
        return self._model.transform(X)

    def fit_transform(
        self,
        X: np.ndarray,
        y: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        X = self._validate_nonneg(X)
        self._model = self._build_model()
        t0 = time.perf_counter()
        result = self._model.fit_transform(X)
        self._fit_time_sec = time.perf_counter() - t0
        self._is_fitted = True
        return result

    def inverse_transform(self, X_reduced: np.ndarray) -> np.ndarray:
        """Reconstruct data as ``X_reduced @ components_``."""
        self._check_fitted()
        return np.dot(X_reduced, self._model.components_)

    # ------------------------------------------------------------------
    # Fitted attributes
    # ------------------------------------------------------------------

    @property
    def components_(self) -> Optional[np.ndarray]:
        """Factor matrix H, shape ``(n_components, n_features)``."""
        return self._model.components_ if self._is_fitted else None

    @property
    def reconstruction_err_(self) -> Optional[float]:
        """Frobenius norm of the reconstruction error (lower is better)."""
        return self._model.reconstruction_err_ if self._is_fitted else None

    # ------------------------------------------------------------------
    # Parameters
    # ------------------------------------------------------------------

    def get_params(self, deep: bool = True) -> Dict[str, Any]:
        return {
            **super().get_params(),
            "init": self.init,
            "solver": self.solver,
            "max_iter": self.max_iter,
            "tol": self.tol,
            "l1_ratio": self.l1_ratio,
            "alpha_W": self.alpha_W,
            "alpha_H": self.alpha_H,
        }

    def get_evaluation_metrics(
        self,
        X_original: np.ndarray,
        X_reduced: np.ndarray,
    ) -> Dict[str, Any]:
        if not self._is_fitted:
            return {}
        X_rec = self.inverse_transform(X_reduced)
        mse = float(np.mean((X_original - X_rec) ** 2))
        return {
            "reconstruction_mse": mse,
            "reconstruction_err_frobenius": self.reconstruction_err_,
        }

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _validate_nonneg(self, X: np.ndarray) -> np.ndarray:
        X = self._validate(X)
        if np.any(X < 0):
            raise ValidationError(
                "NMF requires all input values to be non-negative (≥ 0). "
                "Your data contains negative values. Do not apply StandardScaler "
                "or mean-centring before NMF. Use raw counts or non-negative features."
            )
        return X

    def _build_model(self) -> NMF:
        return NMF(
            n_components=self.n_components,
            init=self.init,
            solver=self.solver,
            max_iter=self.max_iter,
            tol=self.tol,
            l1_ratio=self.l1_ratio,
            alpha_W=self.alpha_W,
            alpha_H=self.alpha_H,
            random_state=self.random_state,
        )

    def get_interpretation(self) -> str:
        return (
            "NMF (Non-negative Matrix Factorisation)\n"
            "  Linear | Deterministic (nndsvd init) | Parts-based\n\n"
            "  Factorises X ≈ W @ H with W, H ≥ 0. Because components cannot\n"
            "  cancel each other, the result is a parts-based representation:\n"
            "  each component explains an additive part of the data.\n\n"
            "  Best for: text topic modelling, image parts decomposition,\n"
            "             spectral data, recommendation systems, count data.\n"
            "  Avoid when: data has negative values (use PCA instead).\n\n"
            "  *** IMPORTANT ***\n"
            "  - Input must be non-negative. Do NOT use StandardScaler first.\n"
            "  - Components are interpretable as 'parts' of the data.\n"
            "  - Reconstruction error (Frobenius norm) measures fit quality."
        )
