"""Runtime measurement utilities."""
from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Generator, Tuple

import numpy as np


@contextmanager
def timer() -> Generator[dict, None, None]:
    """Context manager that records elapsed wall-clock time.

    Usage::

        with timer() as t:
            do_something()
        print(t["elapsed_sec"])
    """
    result: dict = {}
    t0 = time.perf_counter()
    try:
        yield result
    finally:
        result["elapsed_sec"] = time.perf_counter() - t0


def measure_fit_transform(
    reducer: object,
    X: np.ndarray,
) -> Tuple[np.ndarray, float]:
    """Fit and transform ``X``, returning the embedding and elapsed time.

    Parameters
    ----------
    reducer:
        Any dimkit reducer (or sklearn-compatible object with
        ``fit_transform``).
    X:
        Input data array.

    Returns
    -------
    X_reduced : np.ndarray
        Reduced embedding.
    elapsed_sec : float
        Wall-clock time in seconds.
    """
    t0 = time.perf_counter()
    X_reduced = reducer.fit_transform(X)  # type: ignore[union-attr]
    elapsed = time.perf_counter() - t0
    return X_reduced, elapsed
