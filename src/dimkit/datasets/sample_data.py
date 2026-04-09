"""
Built-in sample datasets for demos and tests.

All loaders return ``(X, y, feature_names)`` triples where ``X`` is a
float64 ndarray, ``y`` is an integer label array, and ``feature_names``
is a list of strings.
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np


def load_iris() -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Load the Iris dataset (150 samples, 4 features, 3 classes).

    Returns
    -------
    X : np.ndarray, shape (150, 4)
    y : np.ndarray, shape (150,) — integer class labels 0/1/2
    feature_names : list of str
    """
    from sklearn.datasets import load_iris as _load_iris

    data = _load_iris()
    return data.data.astype(np.float64), data.target, list(data.feature_names)


def load_digits(n_class: int = 10) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Load the Digits dataset (up to 1797 samples, 64 features).

    Parameters
    ----------
    n_class:
        Number of digit classes to include (1–10).

    Returns
    -------
    X : np.ndarray, shape (n_samples, 64)
    y : np.ndarray, shape (n_samples,)
    feature_names : list of str
    """
    from sklearn.datasets import load_digits as _load_digits

    data = _load_digits(n_class=n_class)
    return (
        data.data.astype(np.float64),
        data.target,
        [f"pixel_{i}" for i in range(data.data.shape[1])],
    )


def make_blobs(
    n_samples: int = 300,
    n_features: int = 10,
    n_centers: int = 4,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Generate an isotropic Gaussian blob dataset.

    Parameters
    ----------
    n_samples:
        Total number of samples.
    n_features:
        Dimensionality of the feature space.
    n_centers:
        Number of cluster centres.
    random_state:
        Seed for reproducibility.

    Returns
    -------
    X : np.ndarray, shape (n_samples, n_features)
    y : np.ndarray, shape (n_samples,) — cluster indices
    feature_names : list of str
    """
    from sklearn.datasets import make_blobs as _make_blobs

    X, y = _make_blobs(
        n_samples=n_samples,
        n_features=n_features,
        centers=n_centers,
        random_state=random_state,
    )
    return X.astype(np.float64), y, [f"feature_{i}" for i in range(n_features)]


def make_swiss_roll(
    n_samples: int = 500,
    noise: float = 0.1,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Generate a 3D Swiss roll manifold dataset.

    Useful for demonstrating manifold methods (Isomap, LLE) vs linear ones
    (PCA), because PCA cannot unfold the roll while Isomap can.

    Parameters
    ----------
    n_samples:
        Number of samples.
    noise:
        Gaussian noise standard deviation.
    random_state:
        Seed.

    Returns
    -------
    X : np.ndarray, shape (n_samples, 3)
    t : np.ndarray, shape (n_samples,) — position along the roll (continuous)
    feature_names : list of str
    """
    from sklearn.datasets import make_swiss_roll as _make_swiss_roll

    X, t = _make_swiss_roll(n_samples=n_samples, noise=noise, random_state=random_state)
    return X.astype(np.float64), t, ["x", "y", "z"]
