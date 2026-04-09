"""
Hyperparameter sweep utilities.

``ParameterSweep`` runs a reducer repeatedly across a range of values for a
single hyperparameter, scoring each configuration by trustworthiness and
runtime. This is the practical way to tune perplexity for t-SNE,
n_neighbors for UMAP/Isomap, or the kernel for KernelPCA.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Type

import numpy as np

from dimkit.base import BaseReducer
from dimkit.metrics.preservation import trustworthiness as _trustworthiness

logger = logging.getLogger(__name__)


@dataclass
class SweepPoint:
    """Result for a single parameter value in a sweep.

    Attributes
    ----------
    param_value:
        The parameter value used.
    embedding:
        The resulting embedding, or ``None`` on error.
    runtime_sec:
        Fit/transform wall-clock time.
    trustworthiness:
        Neighbourhood preservation score (0–1), or ``None`` on error.
    error:
        Error message if the run failed.
    """

    param_value: Any
    embedding: Optional[np.ndarray]
    runtime_sec: float
    trustworthiness: Optional[float]
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "param_value": self.param_value,
            "runtime_sec": round(self.runtime_sec, 4),
            "trustworthiness": self.trustworthiness,
            "error": self.error,
        }


@dataclass
class SweepResult:
    """Aggregated results from a :class:`ParameterSweep` run.

    Attributes
    ----------
    reducer_class:
        The reducer class that was swept.
    param_name:
        The parameter that was varied.
    points:
        One :class:`SweepPoint` per parameter value.
    """

    reducer_class_name: str
    param_name: str
    points: List[SweepPoint]

    def summary(self) -> "object":
        """Return a :class:`pandas.DataFrame` of the sweep results."""
        import pandas as pd  # noqa: PLC0415

        return pd.DataFrame([p.to_dict() for p in self.points])

    def best(self, metric: str = "trustworthiness") -> Optional[SweepPoint]:
        """Return the sweep point with the highest value of ``metric``.

        Parameters
        ----------
        metric:
            ``"trustworthiness"`` (default) or ``"runtime_sec"`` (returns
            the fastest configuration).
        """
        valid = [p for p in self.points if p.error is None]
        if not valid:
            return None
        if metric == "trustworthiness":
            scored = [p for p in valid if p.trustworthiness is not None]
            return max(scored, key=lambda p: p.trustworthiness) if scored else None
        if metric == "runtime_sec":
            return min(valid, key=lambda p: p.runtime_sec)
        raise ValueError(f"Unknown metric '{metric}'. Choose 'trustworthiness' or 'runtime_sec'.")

    def plot(
        self,
        metric: str = "trustworthiness",
        ax: Optional[object] = None,
        figsize: tuple = (7, 4),
        save_path: Optional[str] = None,
    ) -> object:
        """Plot metric vs. parameter value.

        Parameters
        ----------
        metric:
            ``"trustworthiness"`` or ``"runtime_sec"``.
        ax:
            Existing matplotlib ``Axes``. Created if ``None``.
        figsize:
            Figure size.
        save_path:
            If given, save the figure here.

        Returns
        -------
        matplotlib ``Axes``.
        """
        import matplotlib.pyplot as plt  # noqa: PLC0415

        valid = [p for p in self.points if p.error is None]
        xs = [p.param_value for p in valid]
        ys = [getattr(p, metric) for p in valid]

        if ax is None:
            _, ax = plt.subplots(figsize=figsize)

        ax.plot(xs, ys, "o-", color="steelblue", linewidth=2, markersize=7)

        best_pt = self.best(metric)
        if best_pt and best_pt.error is None:
            best_y = getattr(best_pt, metric)
            ax.axvline(
                best_pt.param_value,
                linestyle="--",
                color="darkorange",
                alpha=0.7,
                label=f"Best: {best_pt.param_value} ({best_y:.4f})",
            )
            ax.legend()

        ax.set_xlabel(self.param_name)
        ylabel = "Trustworthiness" if metric == "trustworthiness" else "Runtime (s)"
        ax.set_ylabel(ylabel)
        ax.set_title(
            f"{self.reducer_class_name} — {self.param_name} sweep"
        )
        ax.grid(True, linestyle="--", alpha=0.4)

        if save_path:
            ax.get_figure().savefig(save_path, bbox_inches="tight", dpi=150)

        return ax


class ParameterSweep:
    """Sweep a single hyperparameter across a range of values.

    For each value, the reducer is fitted on ``X`` and scored by
    trustworthiness (and runtime). Use this to tune perplexity for t-SNE,
    ``n_neighbors`` for UMAP/Isomap, or the ``kernel`` for KernelPCA.

    Parameters
    ----------
    reducer_class:
        The reducer class to instantiate (e.g. ``TSNEReducer``).
    param_name:
        Name of the hyperparameter to sweep. Must be a valid constructor
        argument of ``reducer_class``.
    param_values:
        Sequence of values to try.
    fixed_params:
        Other constructor arguments held constant during the sweep.
    n_components:
        Embedding dimensionality (applied to all configurations).
    trustworthiness_neighbors:
        ``n_neighbors`` for the trustworthiness metric.
    verbose:
        Print progress.

    Examples
    --------
    >>> from dimkit.tuning import ParameterSweep
    >>> from dimkit import TSNEReducer
    >>> import numpy as np
    >>> X = np.random.default_rng(0).random((200, 20))
    >>> sweep = ParameterSweep(
    ...     TSNEReducer,
    ...     param_name="perplexity",
    ...     param_values=[5, 10, 20, 30, 50],
    ...     fixed_params={"max_iter": 300, "random_state": 42},
    ... )
    >>> result = sweep.fit(X)
    >>> print(result.summary())
    >>> result.plot()
    """

    def __init__(
        self,
        reducer_class: Type[BaseReducer],
        param_name: str,
        param_values: Sequence[Any],
        fixed_params: Optional[Dict[str, Any]] = None,
        n_components: int = 2,
        trustworthiness_neighbors: int = 5,
        verbose: bool = True,
    ) -> None:
        self.reducer_class = reducer_class
        self.param_name = param_name
        self.param_values = list(param_values)
        self.fixed_params = fixed_params or {}
        self.n_components = n_components
        self.trustworthiness_neighbors = trustworthiness_neighbors
        self.verbose = verbose

    def fit(self, X: np.ndarray) -> SweepResult:
        """Run the sweep on ``X``.

        Parameters
        ----------
        X:
            Preprocessed (scaled) input data.

        Returns
        -------
        :class:`SweepResult`
        """
        from dimkit.utils.validation import validate_array  # noqa: PLC0415

        X = validate_array(X)
        points: List[SweepPoint] = []
        cls_name = self.reducer_class.__name__

        for value in self.param_values:
            if self.verbose:
                print(f"  {cls_name}({self.param_name}={value!r})...", end=" ", flush=True)

            params = {
                "n_components": self.n_components,
                **self.fixed_params,
                self.param_name: value,
            }
            try:
                reducer = self.reducer_class(**params)
                t0 = time.perf_counter()
                embedding = reducer.fit_transform(X)
                elapsed = time.perf_counter() - t0

                trust: Optional[float] = None
                try:
                    trust = _trustworthiness(X, embedding, n_neighbors=self.trustworthiness_neighbors)
                except Exception:
                    logger.debug("Trustworthiness failed", exc_info=True)

                point = SweepPoint(
                    param_value=value,
                    embedding=embedding,
                    runtime_sec=elapsed,
                    trustworthiness=trust,
                )
                if self.verbose:
                    trust_str = f"{trust:.4f}" if trust is not None else "n/a"
                    print(f"trust={trust_str}, time={elapsed:.2f}s")

            except Exception as exc:
                err = f"{type(exc).__name__}: {exc}"
                if self.verbose:
                    print(f"FAILED — {err}")
                point = SweepPoint(
                    param_value=value,
                    embedding=None,
                    runtime_sec=0.0,
                    trustworthiness=None,
                    error=err,
                )

            points.append(point)

        return SweepResult(
            reducer_class_name=cls_name,
            param_name=self.param_name,
            points=points,
        )


# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------

def sweep_param(
    reducer_class: Type[BaseReducer],
    X: np.ndarray,
    param_name: str,
    param_values: Sequence[Any],
    fixed_params: Optional[Dict[str, Any]] = None,
    n_components: int = 2,
    trustworthiness_neighbors: int = 5,
    verbose: bool = True,
) -> SweepResult:
    """Convenience wrapper around :class:`ParameterSweep`.

    Parameters
    ----------
    reducer_class:
        Reducer class to sweep.
    X:
        Preprocessed input data.
    param_name:
        Hyperparameter to vary.
    param_values:
        Values to try.
    fixed_params:
        Other constructor arguments held constant.
    n_components:
        Embedding dimensionality.
    trustworthiness_neighbors:
        Neighbours for the trustworthiness score.
    verbose:
        Print progress.

    Returns
    -------
    :class:`SweepResult`

    Examples
    --------
    >>> from dimkit.tuning import sweep_param
    >>> from dimkit import IsomapReducer
    >>> result = sweep_param(
    ...     IsomapReducer, X,
    ...     param_name="n_neighbors",
    ...     param_values=[3, 5, 10, 15, 20],
    ... )
    >>> print(result.summary())
    """
    return ParameterSweep(
        reducer_class=reducer_class,
        param_name=param_name,
        param_values=param_values,
        fixed_params=fixed_params,
        n_components=n_components,
        trustworthiness_neighbors=trustworthiness_neighbors,
        verbose=verbose,
    ).fit(X)
