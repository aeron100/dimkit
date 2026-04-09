"""
Reconstruction quality metrics.

Used for reducers that support ``inverse_transform`` (PCA, TruncatedSVD,
FastICA, Autoencoder).
"""
from __future__ import annotations

import numpy as np


def reconstruction_mse(X_original: np.ndarray, X_reconstructed: np.ndarray) -> float:
    """Mean squared error between original and reconstructed data.

    Parameters
    ----------
    X_original:
        Original (scaled) data, shape ``(n_samples, n_features)``.
    X_reconstructed:
        Reconstructed data from ``inverse_transform``.

    Returns
    -------
    float — lower is better.
    """
    X_original = np.asarray(X_original, dtype=np.float64)
    X_reconstructed = np.asarray(X_reconstructed, dtype=np.float64)
    return float(np.mean((X_original - X_reconstructed) ** 2))


def reconstruction_mae(X_original: np.ndarray, X_reconstructed: np.ndarray) -> float:
    """Mean absolute error between original and reconstructed data.

    Parameters
    ----------
    X_original:
        Original data.
    X_reconstructed:
        Reconstructed data.

    Returns
    -------
    float — lower is better.
    """
    X_original = np.asarray(X_original, dtype=np.float64)
    X_reconstructed = np.asarray(X_reconstructed, dtype=np.float64)
    return float(np.mean(np.abs(X_original - X_reconstructed)))


def relative_reconstruction_error(
    X_original: np.ndarray,
    X_reconstructed: np.ndarray,
) -> float:
    """Reconstruction error normalised by the variance of the original data.

    A value of 0 means perfect reconstruction; a value of 1 means the
    reconstruction is as poor as predicting the mean everywhere.

    Parameters
    ----------
    X_original:
        Original data.
    X_reconstructed:
        Reconstructed data.

    Returns
    -------
    float — lower is better. Values > 1 indicate reconstruction worse than mean.
    """
    X_original = np.asarray(X_original, dtype=np.float64)
    X_reconstructed = np.asarray(X_reconstructed, dtype=np.float64)
    numerator = float(np.mean((X_original - X_reconstructed) ** 2))
    denominator = float(np.var(X_original))
    if denominator == 0.0:
        return 0.0
    return numerator / denominator
