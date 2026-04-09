"""KernelPCA reducer — nonlinear PCA via the kernel trick."""
from __future__ import annotations

import time
from typing import Any, Dict, Literal, Optional

import numpy as np
from sklearn.decomposition import KernelPCA

from dimkit.base import BaseReducer

KernelType = Literal["linear", "poly", "rbf", "sigmoid", "cosine", "precomputed"]


class KernelPCAReducer(BaseReducer):
    """Dimensionality reduction using Kernel PCA.

    Extends PCA to nonlinear manifolds by implicitly mapping the data into a
    high-dimensional kernel feature space and then applying PCA there. The
    choice of kernel determines what kind of nonlinear structure is captured.

    Parameters
    ----------
    n_components:
        Number of components to retain.
    random_state:
        Seed for the eigensolver when ``eigen_solver="randomized"``.
    kernel:
        Kernel function:
        - ``"linear"`` — equivalent to standard PCA.
        - ``"rbf"`` — radial basis / Gaussian; good general-purpose choice.
        - ``"poly"`` — polynomial kernel.
        - ``"sigmoid"`` — sigmoid (hyperbolic tangent) kernel.
        - ``"cosine"`` — angle-based similarity.
        - ``"precomputed"`` — pass a pre-built kernel matrix as ``X``.
    gamma:
        Kernel coefficient for ``"rbf"``, ``"poly"``, ``"sigmoid"``.
        Defaults to ``1 / n_features`` when ``None``.
    degree:
        Degree for the polynomial kernel.
    coef0:
        Independent term for ``"poly"`` and ``"sigmoid"`` kernels.
    fit_inverse_transform:
        If True, learn an approximate inverse mapping (enables
        ``inverse_transform``). Adds computation cost.
    eigen_solver:
        ``"auto"``, ``"dense"``, ``"arpack"``, or ``"randomized"``.

    Attributes
    ----------
    lambdas_ : np.ndarray or None
        Eigenvalues of the centred kernel matrix (after fitting).
    alphas_ : np.ndarray or None
        Eigenvectors of the centred kernel matrix.

    Examples
    --------
    >>> from dimkit import KernelPCAReducer
    >>> import numpy as np
    >>> X = np.random.default_rng(0).random((100, 10))
    >>> reducer = KernelPCAReducer(n_components=2, kernel="rbf", gamma=0.1)
    >>> X_2d = reducer.fit_transform(X)
    """

    method_name = "KernelPCA"
    method_family = "nonlinear"
    linearity = "nonlinear"
    deterministic = True
    supports_transform = True
    supports_explained_variance = False
    supports_inverse_transform = True   # when fit_inverse_transform=True
    scalability = "medium"

    def __init__(
        self,
        n_components: int = 2,
        random_state: int = 42,
        kernel: KernelType = "rbf",
        gamma: Optional[float] = None,
        degree: int = 3,
        coef0: float = 1.0,
        fit_inverse_transform: bool = False,
        eigen_solver: str = "auto",
    ) -> None:
        super().__init__(n_components=n_components, random_state=random_state)
        self.kernel = kernel
        self.gamma = gamma
        self.degree = degree
        self.coef0 = coef0
        self.fit_inverse_transform = fit_inverse_transform
        self.eigen_solver = eigen_solver
        self._model: Optional[KernelPCA] = None

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> "KernelPCAReducer":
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
        """Approximate inverse mapping back to the original feature space.

        Only available when ``fit_inverse_transform=True``.
        """
        self._check_fitted()
        if not self.fit_inverse_transform:
            raise RuntimeError(
                "inverse_transform requires fit_inverse_transform=True. "
                "Re-create the reducer with fit_inverse_transform=True and refit."
            )
        return self._model.inverse_transform(X_reduced)

    # ------------------------------------------------------------------
    # Fitted attributes
    # ------------------------------------------------------------------

    @property
    def lambdas_(self) -> Optional[np.ndarray]:
        """Eigenvalues of the centred kernel matrix."""
        return self._model.eigenvalues_ if self._is_fitted else None

    @property
    def alphas_(self) -> Optional[np.ndarray]:
        """Eigenvectors of the centred kernel matrix."""
        return self._model.eigenvectors_ if self._is_fitted else None

    # ------------------------------------------------------------------
    # Parameters
    # ------------------------------------------------------------------

    def get_params(self, deep: bool = True) -> Dict[str, Any]:
        return {
            **super().get_params(),
            "kernel": self.kernel,
            "gamma": self.gamma,
            "degree": self.degree,
            "coef0": self.coef0,
            "fit_inverse_transform": self.fit_inverse_transform,
            "eigen_solver": self.eigen_solver,
        }

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _build_model(self) -> KernelPCA:
        return KernelPCA(
            n_components=self.n_components,
            kernel=self.kernel,
            gamma=self.gamma,
            degree=self.degree,
            coef0=self.coef0,
            fit_inverse_transform=self.fit_inverse_transform,
            eigen_solver=self.eigen_solver,
            random_state=self.random_state,
        )

    def get_interpretation(self) -> str:
        return (
            f"KernelPCA (kernel='{self.kernel}')\n"
            "  Nonlinear | Deterministic | Kernel feature space\n\n"
            "  Applies the kernel trick to map data into an implicit high-\n"
            "  dimensional feature space, then applies PCA there. Different\n"
            "  kernels capture different nonlinear relationships:\n"
            "    - 'rbf'    — general-purpose, captures local similarity\n"
            "    - 'poly'   — polynomial interactions\n"
            "    - 'cosine' — angle-based, good for text/sparse data\n"
            "    - 'linear' — equivalent to standard PCA\n\n"
            "  Best for: nonlinear structure that a specific kernel can model;\n"
            "             when you want PCA-like interpretability with nonlinearity.\n"
            "  Avoid when: the right kernel choice is unclear (try UMAP instead).\n"
            "  Caution: kernel and gamma hyperparameters require tuning; rbf gamma\n"
            "           should be on the order of 1/n_features."
        )
