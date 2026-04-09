"""
CSV and DataFrame convenience loaders.

These helpers handle the common pre-reducer workflow: load a file or
DataFrame, separate the target column, drop excluded columns, validate
that the remaining features are numeric, and optionally scale.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Literal, Optional, Tuple, Union

import numpy as np

logger = logging.getLogger(__name__)

ScalingMethod = Literal["standard", "minmax", "robust", "none"]


def load_csv(
    path: Union[str, Path],
    target_col: Optional[str] = None,
    exclude_cols: Optional[List[str]] = None,
    scale: ScalingMethod = "none",
    encoding: str = "utf-8",
    na_strategy: Literal["raise", "mean", "median", "drop"] = "raise",
) -> Tuple[np.ndarray, Optional[np.ndarray], List[str]]:
    """Load a CSV file and prepare it for dimensionality reduction.

    Parameters
    ----------
    path:
        Path to the CSV file.
    target_col:
        Column name to use as labels (``y``). Excluded from ``X``.
        Pass ``None`` to return ``y=None``.
    exclude_cols:
        Additional columns to drop before building ``X`` (e.g. ID columns).
    scale:
        Optional scaling to apply to ``X``:
        - ``"none"`` (default) — return raw values.
        - ``"standard"`` — zero mean, unit variance.
        - ``"minmax"`` — scale to [0, 1].
        - ``"robust"`` — median / IQR scaling.
    encoding:
        CSV file encoding.
    na_strategy:
        How to handle missing values in feature columns:
        - ``"raise"`` (default) — raise ``ValidationError`` if NaN found.
        - ``"mean"`` / ``"median"`` — impute per-column.
        - ``"drop"`` — drop rows with any missing value.

    Returns
    -------
    X : np.ndarray, shape (n_samples, n_features)
    y : np.ndarray of shape (n_samples,) or ``None``
    feature_names : list of str

    Raises
    ------
    FileNotFoundError
        If ``path`` does not exist.
    ValueError
        If non-numeric feature columns remain after exclusions.
    dimkit.exceptions.ValidationError
        If ``na_strategy="raise"`` and NaN values are present.

    Examples
    --------
    >>> from dimkit.datasets import load_csv
    >>> X, y, features = load_csv("iris.csv", target_col="species", scale="standard")
    """
    import pandas as pd  # noqa: PLC0415
    from dimkit.exceptions import ValidationError  # noqa: PLC0415

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {path}")

    df = pd.read_csv(path, encoding=encoding)
    logger.info("Loaded %s: %d rows × %d columns", path.name, *df.shape)

    # Extract target
    y: Optional[np.ndarray] = None
    if target_col is not None:
        if target_col not in df.columns:
            raise ValueError(
                f"target_col '{target_col}' not found. "
                f"Available columns: {list(df.columns)}"
            )
        y_raw = df.pop(target_col)
        # Encode string labels to integers
        if y_raw.dtype == object:
            cats = pd.Categorical(y_raw)
            y = cats.codes.astype(np.int64)
            logger.info(
                "Encoded target '%s' → integers. Classes: %s",
                target_col,
                list(cats.categories),
            )
        else:
            y = y_raw.to_numpy()

    # Drop excluded columns
    for col in (exclude_cols or []):
        if col in df.columns:
            df = df.drop(columns=[col])
            logger.info("Dropped column '%s'", col)
        else:
            logger.warning("exclude_cols: column '%s' not found — skipping.", col)

    # Keep only numeric columns
    non_numeric = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
        raise ValueError(
            f"Non-numeric columns remain after exclusions: {non_numeric}. "
            "Encode categorical columns before calling load_csv, or add them to "
            "exclude_cols."
        )

    feature_names = list(df.columns)

    # Handle missing values
    if df.isnull().any().any():
        if na_strategy == "raise":
            raise ValidationError(
                "Feature columns contain NaN values. "
                "Use na_strategy='mean', 'median', or 'drop' to handle them, "
                "or fix the source data."
            )
        elif na_strategy == "drop":
            n_before = len(df)
            df = df.dropna()
            if y is not None:
                y = y[df.index]
            df = df.reset_index(drop=True)
            logger.info("Dropped %d rows with missing values.", n_before - len(df))
        else:
            from sklearn.impute import SimpleImputer  # noqa: PLC0415
            imp = SimpleImputer(strategy=na_strategy)
            df = pd.DataFrame(imp.fit_transform(df), columns=feature_names)

    X = df.to_numpy(dtype=np.float64)

    # Optional scaling
    if scale != "none":
        from dimkit.utils.preprocessing import scale_features  # noqa: PLC0415
        X, _ = scale_features(X, method=scale)

    logger.info(
        "Prepared X: shape=%s, scale='%s', target='%s'",
        X.shape,
        scale,
        target_col,
    )
    return X, y, feature_names


def load_dataframe(
    df: "object",  # pd.DataFrame
    target_col: Optional[str] = None,
    exclude_cols: Optional[List[str]] = None,
    scale: ScalingMethod = "none",
    na_strategy: Literal["raise", "mean", "median", "drop"] = "raise",
) -> Tuple[np.ndarray, Optional[np.ndarray], List[str]]:
    """Prepare a pandas DataFrame for dimensionality reduction.

    This is the in-memory equivalent of :func:`load_csv`. Accepts a
    ``pd.DataFrame`` directly rather than reading from disk.

    Parameters
    ----------
    df:
        Input DataFrame.
    target_col:
        Column name to use as labels. Excluded from ``X``.
    exclude_cols:
        Columns to drop before building ``X``.
    scale:
        Scaling method: ``"none"``, ``"standard"``, ``"minmax"``,
        ``"robust"``.
    na_strategy:
        Missing value handling: ``"raise"``, ``"mean"``, ``"median"``,
        ``"drop"``.

    Returns
    -------
    X : np.ndarray
    y : np.ndarray or None
    feature_names : list of str

    Examples
    --------
    >>> import pandas as pd
    >>> from dimkit.datasets import load_dataframe
    >>> df = pd.read_csv("wine.csv")
    >>> X, y, features = load_dataframe(df, target_col="quality", scale="standard")
    """
    import pandas as pd  # noqa: PLC0415
    import tempfile  # noqa: PLC0415
    import os  # noqa: PLC0415

    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(df).__name__}.")

    # Write to a temp CSV and delegate to load_csv for consistent logic
    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
        df.to_csv(f, index=False)
        tmp_path = f.name

    try:
        return load_csv(
            tmp_path,
            target_col=target_col,
            exclude_cols=exclude_cols,
            scale=scale,
            na_strategy=na_strategy,
        )
    finally:
        os.unlink(tmp_path)
