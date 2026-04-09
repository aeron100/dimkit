"""LLE reducer — locally linear embedding."""
from __future__ import annotations

import time
from typing import Any, Dict, Literal, Optional

import numpy as np
from sklearn.manifold import LocallyLinearEmbedding

from dimkit.base import BaseReducer

LLEMethod = Literal["standard", "hessian", "modified", "ltsa"]


class LLEReducer(BaseReducer):
    """Dimensionality reduction using Locally Linear Embedding.

    LLE reconstructs each data point as a weighted linear combination of its
    neighbours and finds a low-D embedding that preserves those weights.
    It captures local linear manifold structure without a global distance
    metric.

    Parameters
    ----------
    n_components:
        Number of embedding dimensions.
    random_state:
        Seed (used only by the ARPACK eigensolver).
    n_neighbors:
        Number of neighbours per point. Must be larger than n_components
        for hessian and ltsa variants.
    method:
        LLE variant:
        - ``"standard"`` — original LLE.
        - ``"hessian"`` — Hessian eigenmaps; more accurate on curved manifolds.
        - ``"modified"`` — modified LLE; handles degenerate cases better.
        - ``"ltsa"`` — local tangent space alignment.
    reg:
        Regularisation parameter for neighbourhood weight computation.

    Examples
    --------
    >>> from dimkit import LLEReducer
    >>> import numpy as np
    >>> X = np.random.default_rng(0).random((200, 10))
    >>> reducer = LLEReducer(n_components=2, n_neighbors=10)
    >>> X_2d = reducer.fit_transform(X)
    """

    method_name = "LLE"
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
        n_neighbors: int = 10,
        method: LLEMethod = "standard",
        reg: float = 1e-3,
    ) -> None:
        super().__init__(n_components=n_components, random_state=random_state)
        self.n_neighbors = n_neighbors
        self.method = method
        self.reg = reg
        self._model: Optional[LocallyLinearEmbedding] = None

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> "LLEReducer":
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
        return self._model.reconstruction_error_ if self._is_fitted else None

    # ------------------------------------------------------------------
    # Parameters
    # ------------------------------------------------------------------

    def get_params(self, deep: bool = True) -> Dict[str, Any]:
        return {
            **super().get_params(),
            "n_neighbors": self.n_neighbors,
            "method": self.method,
            "reg": self.reg,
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

    def _build_model(self) -> LocallyLinearEmbedding:
        return LocallyLinearEmbedding(
            n_components=self.n_components,
            n_neighbors=self.n_neighbors,
            method=self.method,
            reg=self.reg,
            random_state=self.random_state,
        )

    def get_interpretation(self) -> str:
        return (
            "LLE (Locally Linear Embedding)\n"
            "  Nonlinear | Deterministic | Local linear manifold\n\n"
            "  Reconstructs each point as a weighted sum of its k-nearest\n"
            "  neighbours, then finds a low-D embedding that preserves those\n"
            "  reconstruction weights.\n\n"
            "  Best for: tightly sampled smooth manifolds, local structure.\n"
            "  Avoid when: data is noisy, sparse, or not on a smooth manifold.\n"
            "  Caution: n_neighbors must be carefully chosen; hessian/ltsa\n"
            "           variants require n_neighbors > n_components."
        )
