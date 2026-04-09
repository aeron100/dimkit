"""
Abstract base class for all dimkit reducers.

Every reducer in dimkit inherits from ``BaseReducer`` and must implement
``fit`` and ``transform``. Class-level metadata attributes describe the
method's capabilities so the comparison and visualization modules can adapt
automatically.
"""
from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

from dimkit.exceptions import NotFittedError, TransformNotSupportedError
from dimkit.utils.validation import validate_array, validate_n_components

logger = logging.getLogger(__name__)


class BaseReducer(BaseEstimator, TransformerMixin, ABC):
    """Abstract base for all dimensionality reduction wrappers.

    Subclasses set class-level capability flags and implement ``fit`` /
    ``transform``. The ``fit_transform`` default calls both; override it when
    the underlying library provides a more efficient combined path.

    Class Attributes
    ----------------
    method_name : str
        Human-readable name (e.g. "PCA").
    method_family : str
        Broad family: "linear", "manifold", "deep".
    linearity : str
        "linear" or "nonlinear".
    deterministic : bool
        True if the algorithm always produces identical output given the same
        ``random_state``.
    supports_transform : bool
        True if ``transform`` works on data not seen during ``fit``.
    supports_explained_variance : bool
        True if ``explained_variance_ratio_`` is available after fitting.
    supports_inverse_transform : bool
        True if ``inverse_transform`` can reconstruct original-space data.
    scalability : str
        Rough guidance: "high", "medium", "low".
    """

    # --- Override these in every subclass ---
    method_name: str = "BaseReducer"
    method_family: str = "unknown"
    linearity: str = "unknown"
    deterministic: bool = True
    supports_transform: bool = True
    supports_explained_variance: bool = False
    supports_inverse_transform: bool = False
    scalability: str = "medium"

    def __init__(
        self,
        n_components: int = 2,
        random_state: int = 42,
    ) -> None:
        self.n_components = n_components
        self.random_state = random_state
        self._is_fitted: bool = False
        self._fit_time_sec: Optional[float] = None

    # ------------------------------------------------------------------
    # Core API — must be implemented by every subclass
    # ------------------------------------------------------------------

    @abstractmethod
    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> "BaseReducer":
        """Fit the reducer to ``X``.

        Parameters
        ----------
        X:
            Numeric array of shape ``(n_samples, n_features)``. Must be free
            of NaN and infinite values.
        y:
            Ignored. Present for API compatibility with sklearn pipelines.

        Returns
        -------
        self
        """

    @abstractmethod
    def transform(self, X: np.ndarray) -> np.ndarray:
        """Project ``X`` into the reduced space.

        Parameters
        ----------
        X:
            Numeric array of shape ``(n_samples, n_features)``.

        Returns
        -------
        Embedding of shape ``(n_samples, n_components)``.

        Raises
        ------
        NotFittedError
            If ``fit`` has not been called.
        TransformNotSupportedError
            If the method does not support out-of-sample projection.
        """

    def fit_transform(
        self,
        X: np.ndarray,
        y: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Fit and transform in a single step.

        The default implementation calls ``fit`` then ``transform``. Override
        this when the underlying library exposes a more efficient combined path
        (e.g. ``sklearn`` t-SNE, ``sklearn`` MDS).
        """
        return self.fit(X, y).transform(X)

    # ------------------------------------------------------------------
    # Optional extension — override in subclasses that support it
    # ------------------------------------------------------------------

    def inverse_transform(self, X_reduced: np.ndarray) -> np.ndarray:
        """Reconstruct original-space data from a reduced embedding.

        Raises
        ------
        NotImplementedError
            If the method does not support inverse mapping.
        """
        raise NotImplementedError(
            f"{self.method_name} does not support inverse_transform."
        )

    # ------------------------------------------------------------------
    # Hyperparameter management (sklearn-compatible)
    # ------------------------------------------------------------------

    def get_params(self, deep: bool = True) -> Dict[str, Any]:
        """Return constructor parameters as a dictionary.

        Parameters
        ----------
        deep:
            Ignored; present for sklearn Pipeline compatibility.
        """
        return {
            "n_components": self.n_components,
            "random_state": self.random_state,
        }

    def set_params(self, **params: Any) -> "BaseReducer":
        """Set constructor parameters.

        Parameters
        ----------
        **params:
            Key-value pairs corresponding to constructor argument names.

        Returns
        -------
        self

        Raises
        ------
        ValueError
            If a parameter name is not recognized.
        """
        valid = set(self.get_params())
        for key, value in params.items():
            if key not in valid:
                raise ValueError(
                    f"'{key}' is not a valid parameter for {self.method_name}. "
                    f"Valid parameters are: {sorted(valid)}"
                )
            setattr(self, key, value)
        # Invalidate prior fit when params change
        self._is_fitted = False
        return self

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    def summary(self) -> Dict[str, Any]:
        """Return a structured summary of this reducer's state and metadata.

        Returns a dictionary suitable for logging, reporting, or serialisation.
        """
        info: Dict[str, Any] = {
            "method_name": self.method_name,
            "method_family": self.method_family,
            "linearity": self.linearity,
            "deterministic": self.deterministic,
            "supports_transform": self.supports_transform,
            "supports_explained_variance": self.supports_explained_variance,
            "supports_inverse_transform": self.supports_inverse_transform,
            "scalability": self.scalability,
            "is_fitted": self._is_fitted,
            "fit_time_sec": self._fit_time_sec,
            "params": self.get_params(),
        }
        return info

    def get_evaluation_metrics(
        self,
        X_original: np.ndarray,
        X_reduced: np.ndarray,
    ) -> Dict[str, Any]:
        """Return method-specific evaluation metrics after fitting.

        Override in subclasses to expose meaningful metrics (e.g. explained
        variance for PCA, stress for MDS). The base implementation returns an
        empty dict.
        """
        return {}

    def get_interpretation(self) -> str:
        """Return a plain-English interpretation of the method.

        Override in every subclass to provide real guidance.
        """
        return f"{self.method_name}: no detailed interpretation available."

    # ------------------------------------------------------------------
    # Internal helpers (use in subclasses)
    # ------------------------------------------------------------------

    def __sklearn_is_fitted__(self) -> bool:
        """Tell sklearn Pipeline machinery whether this estimator is fitted."""
        return self._is_fitted

    def _check_fitted(self) -> None:
        """Raise ``NotFittedError`` if the reducer has not been fitted."""
        if not self._is_fitted:
            raise NotFittedError(self.method_name)

    def _check_transform_supported(self) -> None:
        """Raise ``TransformNotSupportedError`` if out-of-sample transform is unavailable."""
        if not self.supports_transform:
            raise TransformNotSupportedError(self.method_name)

    def _validate(self, X: np.ndarray) -> np.ndarray:
        """Run standard input validation and return a clean float64 array."""
        X = validate_array(X)
        validate_n_components(self.n_components, X.shape[1], X.shape[0])
        return X

    def __repr__(self) -> str:
        params = ", ".join(f"{k}={v!r}" for k, v in self.get_params().items())
        return f"{self.__class__.__name__}({params})"
