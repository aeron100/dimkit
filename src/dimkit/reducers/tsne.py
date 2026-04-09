"""t-SNE reducer — t-distributed stochastic neighbour embedding."""
from __future__ import annotations

import time
from typing import Any, Dict, Optional

import numpy as np
from sklearn.manifold import TSNE

from dimkit.base import BaseReducer
from dimkit.exceptions import TransformNotSupportedError


class TSNEReducer(BaseReducer):
    """Dimensionality reduction using t-SNE.

    t-SNE is designed for **visualization** of high-dimensional data. It
    preserves local neighbourhood structure well, making clusters visually
    separable, but does **not** preserve global distances.

    .. warning::
        ``transform()`` on new data is **not supported** by sklearn's TSNE.
        Always call ``fit_transform()`` on your complete dataset.

    .. warning::
        Inter-cluster distances and cluster sizes in a t-SNE plot are **not
        meaningful**. Do not use them to draw quantitative conclusions.

    Parameters
    ----------
    n_components:
        Number of dimensions in the embedding (2 or 3 for visualization).
    random_state:
        Seed for reproducibility. Always set this — t-SNE is stochastic.
    perplexity:
        Effective number of neighbours. Typical values: 5–50. Values above
        n_samples/3 are unusual.
    learning_rate:
        ``"auto"`` (recommended) or a positive float.
    n_iter:
        Maximum number of optimisation iterations (minimum 250).
    metric:
        Distance metric for the high-dimensional space.

    Examples
    --------
    >>> from dimkit import TSNEReducer
    >>> import numpy as np
    >>> X = np.random.default_rng(0).random((200, 20))
    >>> reducer = TSNEReducer(n_components=2, perplexity=30)
    >>> X_2d = reducer.fit_transform(X)  # use fit_transform, not fit+transform
    """

    method_name = "t-SNE"
    method_family = "manifold"
    linearity = "nonlinear"
    deterministic = False  # stochastic
    supports_transform = False  # explicitly not supported
    supports_explained_variance = False
    supports_inverse_transform = False
    scalability = "low"

    def __init__(
        self,
        n_components: int = 2,
        random_state: int = 42,
        perplexity: float = 30.0,
        learning_rate: Any = "auto",
        max_iter: int = 1000,
        metric: str = "euclidean",
        init: str = "pca",
    ) -> None:
        super().__init__(n_components=n_components, random_state=random_state)
        self.perplexity = perplexity
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.metric = metric
        self.init = init
        self._embedding: Optional[np.ndarray] = None

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> "TSNEReducer":
        """Fit t-SNE.

        Note: this calls ``fit_transform`` internally because sklearn TSNE
        stores the embedding but has no standalone ``fit`` path.
        """
        self.fit_transform(X, y)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Not supported — raises ``TransformNotSupportedError``.

        t-SNE does not support out-of-sample projection. Use
        ``fit_transform()`` on your full dataset instead. If you need
        out-of-sample projection, consider ``UMAPReducer``.
        """
        raise TransformNotSupportedError(
            self.method_name,
            hint=(
                "For out-of-sample projection, use UMAPReducer, which supports "
                "transform() on new data."
            ),
        )

    def fit_transform(
        self,
        X: np.ndarray,
        y: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        X = self._validate(X)
        if self.perplexity >= X.shape[0]:
            raise ValueError(
                f"perplexity ({self.perplexity}) must be less than "
                f"n_samples ({X.shape[0]})."
            )
        model = TSNE(
            n_components=self.n_components,
            perplexity=self.perplexity,
            learning_rate=self.learning_rate,
            max_iter=self.max_iter,
            metric=self.metric,
            init=self.init,
            random_state=self.random_state,
        )
        t0 = time.perf_counter()
        self._embedding = model.fit_transform(X)
        self._fit_time_sec = time.perf_counter() - t0
        self._kl_divergence = model.kl_divergence_
        self._is_fitted = True
        return self._embedding

    # ------------------------------------------------------------------
    # Fitted attributes
    # ------------------------------------------------------------------

    @property
    def kl_divergence_(self) -> Optional[float]:
        """KL divergence after optimisation — lower is better."""
        return getattr(self, "_kl_divergence", None)

    # ------------------------------------------------------------------
    # Parameters
    # ------------------------------------------------------------------

    def get_params(self, deep: bool = True) -> Dict[str, Any]:
        return {
            **super().get_params(),
            "perplexity": self.perplexity,
            "learning_rate": self.learning_rate,
            "max_iter": self.max_iter,
            "metric": self.metric,
            "init": self.init,
        }

    def get_evaluation_metrics(
        self,
        X_original: np.ndarray,
        X_reduced: np.ndarray,
    ) -> Dict[str, Any]:
        metrics: Dict[str, Any] = {}
        if self._is_fitted and self.kl_divergence_ is not None:
            metrics["kl_divergence"] = self.kl_divergence_
        return metrics

    def get_interpretation(self) -> str:
        return (
            "t-SNE (t-Distributed Stochastic Neighbour Embedding)\n"
            "  Nonlinear | Stochastic | Local neighbourhood structure\n\n"
            "  Converts high-dimensional pairwise similarities to a low-D map\n"
            "  using a Student-t distribution to alleviate the crowding problem.\n"
            "  Excellent for revealing cluster structure visually.\n\n"
            "  Best for: 2D/3D visualization, revealing local clusters.\n"
            "  Avoid when: global distances matter, large datasets, or out-of-\n"
            "               sample projection is needed.\n\n"
            "  *** IMPORTANT CAUTIONS ***\n"
            "  - Cluster SIZES and DISTANCES between clusters are NOT interpretable.\n"
            "  - Always set random_state — output varies per run.\n"
            "  - Perplexity strongly affects visual output; try several values.\n"
            "  - Does not support transform() on new data."
        )
