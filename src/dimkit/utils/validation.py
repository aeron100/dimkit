"""
Input validation utilities used across all reducer classes.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from dimkit.exceptions import MissingDependencyError, ValidationError

if TYPE_CHECKING:
    pass


def validate_array(X: object) -> np.ndarray:
    """Convert ``X`` to a clean float64 ndarray and check for common issues.

    Parameters
    ----------
    X:
        Any array-like object (list, ndarray, DataFrame, sparse matrix).

    Returns
    -------
    np.ndarray of shape ``(n_samples, n_features)`` with dtype float64.

    Raises
    ------
    ValidationError
        If the array is not 2-D, contains NaN, or contains infinite values.
    """
    # Handle pandas DataFrames and scipy sparse matrices transparently
    try:
        import pandas as pd
        if isinstance(X, pd.DataFrame):
            X = X.values
    except ImportError:
        pass

    try:
        import scipy.sparse as sp
        if sp.issparse(X):
            X = X.toarray()
    except ImportError:
        pass

    try:
        arr = np.asarray(X, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValidationError(
            f"Could not convert input to a numeric array: {exc}"
        ) from exc

    if arr.ndim != 2:
        raise ValidationError(
            f"Expected a 2-D array, got shape {arr.shape}. "
            "Reshape your data to (n_samples, n_features) before passing it."
        )

    if arr.shape[0] < 2:
        raise ValidationError(
            f"Need at least 2 samples, got {arr.shape[0]}."
        )

    if arr.shape[1] < 1:
        raise ValidationError("Input array has no features (n_features == 0).")

    if np.any(np.isnan(arr)):
        raise ValidationError(
            "Input contains NaN values. Handle missing data before applying "
            "dimensionality reduction. See dimkit.utils.preprocessing for helpers."
        )

    if np.any(np.isinf(arr)):
        raise ValidationError(
            "Input contains infinite values. Check your preprocessing pipeline."
        )

    return arr


def validate_n_components(
    n_components: int,
    n_features: int,
    n_samples: int,
) -> None:
    """Validate that ``n_components`` is a sensible value.

    Parameters
    ----------
    n_components:
        Requested number of output dimensions.
    n_features:
        Number of input features.
    n_samples:
        Number of samples in the dataset.

    Raises
    ------
    ValidationError
        If ``n_components`` is out of bounds.
    """
    if not isinstance(n_components, int) or n_components < 1:
        raise ValidationError(
            f"n_components must be a positive integer, got {n_components!r}."
        )

    if n_components >= n_samples:
        raise ValidationError(
            f"n_components ({n_components}) must be less than "
            f"n_samples ({n_samples})."
        )

    if n_components > n_features:
        raise ValidationError(
            f"n_components ({n_components}) cannot exceed "
            f"n_features ({n_features})."
        )


def check_optional_dependency(package: str, extra: str) -> None:
    """Import ``package`` and raise ``MissingDependencyError`` if absent.

    Parameters
    ----------
    package:
        The import name of the package (e.g. ``"umap"``).
    extra:
        The name of the optional extras group that installs it
        (e.g. ``"umap"`` → ``pip install dimkit[umap]``).

    Raises
    ------
    MissingDependencyError
        If the package cannot be imported.
    """
    import importlib

    if importlib.util.find_spec(package) is None:
        raise MissingDependencyError(package, extra)
