"""
Lightweight preprocessing helpers.

These utilities cover the most common pre-reducer tasks. For production
pipelines, use ``sklearn.preprocessing`` directly or pair these helpers
with an sklearn ``Pipeline``.
"""
from __future__ import annotations

from typing import Literal, Tuple

import numpy as np

from dimkit.utils.validation import validate_array


ScalingMethod = Literal["standard", "minmax", "robust", "none"]


def standardize_features(
    X: np.ndarray,
) -> Tuple[np.ndarray, object]:
    """Zero-mean, unit-variance scaling (StandardScaler).

    Parameters
    ----------
    X:
        2-D numeric array.

    Returns
    -------
    X_scaled : np.ndarray
        Scaled array.
    scaler : sklearn.preprocessing.StandardScaler
        Fitted scaler — use ``scaler.inverse_transform`` to undo scaling.

    Notes
    -----
    Most linear reducers (PCA, FA, ICA) and many manifold methods (t-SNE,
    UMAP) perform better when features have comparable scales.
    """
    from sklearn.preprocessing import StandardScaler

    X = validate_array(X)
    scaler = StandardScaler()
    return scaler.fit_transform(X), scaler


def scale_features(
    X: np.ndarray,
    method: ScalingMethod = "standard",
) -> Tuple[np.ndarray, object]:
    """Scale ``X`` using the chosen strategy.

    Parameters
    ----------
    X:
        2-D numeric array.
    method:
        One of:
        - ``"standard"`` — zero mean, unit variance (recommended default).
        - ``"minmax"`` — scale to [0, 1].
        - ``"robust"`` — median/IQR scaling, less sensitive to outliers.
        - ``"none"`` — return ``X`` unchanged with a no-op placeholder.

    Returns
    -------
    X_scaled : np.ndarray
    scaler : fitted sklearn scaler or ``None`` when method is "none".
    """
    X = validate_array(X)

    if method == "standard":
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
    elif method == "minmax":
        from sklearn.preprocessing import MinMaxScaler
        scaler = MinMaxScaler()
    elif method == "robust":
        from sklearn.preprocessing import RobustScaler
        scaler = RobustScaler()
    elif method == "none":
        return X, None
    else:
        raise ValueError(
            f"Unknown scaling method '{method}'. "
            "Choose from: 'standard', 'minmax', 'robust', 'none'."
        )

    return scaler.fit_transform(X), scaler


def check_for_missing(X: np.ndarray) -> dict:
    """Report missing-value statistics without raising an error.

    Parameters
    ----------
    X:
        2-D numeric array (NaN allowed here, unlike ``validate_array``).

    Returns
    -------
    dict with keys:
    - ``has_missing`` (bool)
    - ``n_missing`` (int)
    - ``missing_fraction`` (float)
    - ``cols_with_missing`` (list[int])
    """
    arr = np.asarray(X, dtype=np.float64)
    nan_mask = np.isnan(arr)
    cols = list(np.where(nan_mask.any(axis=0))[0])
    total = int(nan_mask.sum())
    return {
        "has_missing": bool(total > 0),
        "n_missing": total,
        "missing_fraction": total / arr.size if arr.size else 0.0,
        "cols_with_missing": cols,
    }


def impute_missing(
    X: np.ndarray,
    strategy: Literal["mean", "median", "constant"] = "mean",
    fill_value: float = 0.0,
) -> np.ndarray:
    """Replace NaN values using a simple imputation strategy.

    Parameters
    ----------
    X:
        2-D numeric array, may contain NaN.
    strategy:
        ``"mean"`` or ``"median"`` (per-column) or ``"constant"``.
    fill_value:
        Used only when ``strategy="constant"``.

    Returns
    -------
    Array with NaN values replaced.
    """
    from sklearn.impute import SimpleImputer

    arr = np.asarray(X, dtype=np.float64)
    imp = SimpleImputer(strategy=strategy, fill_value=fill_value)
    return imp.fit_transform(arr)
