"""
Core comparison utilities.

``compare_reducers`` runs multiple reducers on the same dataset, collects
metrics, and returns a structured ``ComparisonReport``.
"""
from __future__ import annotations

import logging
import traceback
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union

import numpy as np

from dimkit.base import BaseReducer
from dimkit.metrics.preservation import trustworthiness
from dimkit.metrics.runtime import measure_fit_transform

logger = logging.getLogger(__name__)


@dataclass
class ReducerResult:
    """Results for a single reducer run.

    Attributes
    ----------
    reducer_name:
        The ``method_name`` of the reducer.
    embedding:
        The reduced embedding array, or ``None`` if an error occurred.
    runtime_sec:
        Wall-clock time for ``fit_transform``.
    n_components:
        Number of embedding dimensions.
    output_shape:
        Shape of the embedding array.
    explained_variance_ratio:
        Per-component explained variance (linear methods only).
    total_explained_variance:
        Sum of explained variance ratios.
    reconstruction_mse:
        Reconstruction MSE for methods that support inverse transform.
    trustworthiness_score:
        Neighbourhood preservation score (0–1, higher is better).
    distance_correlation:
        Pearson correlation of pairwise distances (0–1).
    extra_metrics:
        Any additional method-specific metrics (e.g. stress for MDS).
    notes:
        Important caveats or warnings for this result.
    error:
        Error message if the reducer failed.
    params:
        Parameters passed to this reducer.
    """

    reducer_name: str
    embedding: Optional[np.ndarray]
    runtime_sec: float
    n_components: int
    output_shape: Optional[tuple]
    explained_variance_ratio: Optional[List[float]] = None
    total_explained_variance: Optional[float] = None
    reconstruction_mse: Optional[float] = None
    trustworthiness_score: Optional[float] = None
    distance_correlation: Optional[float] = None
    extra_metrics: Dict[str, Any] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)
    error: Optional[str] = None
    params: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Serialise to a flat dictionary (embedding excluded)."""
        return {
            "reducer": self.reducer_name,
            "runtime_sec": round(self.runtime_sec, 4),
            "n_components": self.n_components,
            "output_shape": self.output_shape,
            "total_explained_variance": self.total_explained_variance,
            "reconstruction_mse": self.reconstruction_mse,
            "trustworthiness": self.trustworthiness_score,
            "distance_correlation": self.distance_correlation,
            "error": self.error,
            **{f"extra_{k}": v for k, v in self.extra_metrics.items()},
        }


@dataclass
class ComparisonReport:
    """Aggregated results from ``compare_reducers``.

    Attributes
    ----------
    results:
        One ``ReducerResult`` per reducer.
    """

    results: List[ReducerResult]

    def summary(self) -> "object":
        """Return a :class:`pandas.DataFrame` summary table.

        Raises
        ------
        ImportError
            If pandas is not installed.
        """
        import pandas as pd  # noqa: PLC0415

        rows = [r.to_dict() for r in self.results]
        return pd.DataFrame(rows)

    def successful(self) -> List[ReducerResult]:
        """Return only results where the reducer did not error."""
        return [r for r in self.results if r.error is None]

    def best_trustworthiness(self) -> Optional[ReducerResult]:
        """Return the result with the highest trustworthiness score."""
        scored = [r for r in self.successful() if r.trustworthiness_score is not None]
        return max(scored, key=lambda r: r.trustworthiness_score) if scored else None

    def fastest(self) -> Optional[ReducerResult]:
        """Return the result with the shortest runtime."""
        ok = self.successful()
        return min(ok, key=lambda r: r.runtime_sec) if ok else None

    def __repr__(self) -> str:
        names = [r.reducer_name for r in self.results]
        return f"ComparisonReport(reducers={names})"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def compare_reducers(
    X: np.ndarray,
    reducers: List[Union[BaseReducer, str]],
    n_components: int = 2,
    compute_trustworthiness: bool = True,
    trustworthiness_neighbors: int = 5,
    compute_distance_correlation: bool = False,
    distance_correlation_sample: int = 500,
    random_state: int = 42,
    verbose: bool = True,
) -> ComparisonReport:
    """Run multiple reducers on the same dataset and collect evaluation metrics.

    Parameters
    ----------
    X:
        Input data, shape ``(n_samples, n_features)``. Should be preprocessed
        (scaled) before passing.
    reducers:
        List of reducer instances or shorthand strings (``"pca"``, ``"tsne"``,
        ``"umap"``, ``"isomap"``, ``"lle"``, ``"svd"``, ``"fa"``, ``"mds"``,
        ``"spectral"``).
    n_components:
        Used when constructing reducers from string shorthands.
    compute_trustworthiness:
        Whether to compute trustworthiness scores. Adds some overhead.
    trustworthiness_neighbors:
        ``n_neighbors`` passed to :func:`~dimkit.metrics.preservation.trustworthiness`.
    compute_distance_correlation:
        Whether to compute pairwise distance correlation. Can be slow for large
        datasets.
    distance_correlation_sample:
        Subsample size for distance correlation computation.
    random_state:
        Seed used when constructing string-shorthand reducers.
    verbose:
        Print progress to stdout.

    Returns
    -------
    :class:`ComparisonReport`

    Examples
    --------
    >>> from dimkit.compare import compare_reducers
    >>> from dimkit import PCAReducer, TSNEReducer
    >>> import numpy as np
    >>> X = np.random.default_rng(0).random((200, 20))
    >>> report = compare_reducers(X, [PCAReducer(n_components=2), TSNEReducer(n_components=2)])
    >>> print(report.summary())
    """
    from dimkit.utils.validation import validate_array  # noqa: PLC0415

    X = validate_array(X)
    reducer_objects = _resolve_reducers(reducers, n_components, random_state)
    results: List[ReducerResult] = []

    for reducer in reducer_objects:
        name = reducer.method_name
        if verbose:
            print(f"  Running {name}...", end=" ", flush=True)

        try:
            embedding, elapsed = measure_fit_transform(reducer, X)
            metrics = reducer.get_evaluation_metrics(X, embedding)

            trust: Optional[float] = None
            if compute_trustworthiness:
                try:
                    trust = trustworthiness(X, embedding, n_neighbors=trustworthiness_neighbors)
                except Exception:
                    logger.debug("Trustworthiness failed for %s", name, exc_info=True)

            dist_corr: Optional[float] = None
            if compute_distance_correlation:
                try:
                    from dimkit.metrics.preservation import pairwise_distance_correlation  # noqa: PLC0415
                    dist_corr = pairwise_distance_correlation(
                        X, embedding,
                        sample_size=distance_correlation_sample,
                        random_state=random_state,
                    )
                except Exception:
                    logger.debug("Distance correlation failed for %s", name, exc_info=True)

            result = ReducerResult(
                reducer_name=name,
                embedding=embedding,
                runtime_sec=elapsed,
                n_components=reducer.n_components,
                output_shape=embedding.shape,
                explained_variance_ratio=metrics.get("explained_variance_ratio"),
                total_explained_variance=metrics.get("total_explained_variance"),
                reconstruction_mse=metrics.get("reconstruction_mse"),
                trustworthiness_score=trust,
                distance_correlation=dist_corr,
                extra_metrics={
                    k: v for k, v in metrics.items()
                    if k not in {
                        "explained_variance_ratio",
                        "total_explained_variance",
                        "reconstruction_mse",
                    }
                },
                notes=_generate_notes(reducer),
                params=reducer.get_params(),
            )
            if verbose:
                print(f"done ({elapsed:.2f}s)")

        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            logger.warning("Reducer %s failed: %s", name, err_msg)
            if verbose:
                print(f"FAILED — {err_msg}")
            result = ReducerResult(
                reducer_name=name,
                embedding=None,
                runtime_sec=0.0,
                n_components=n_components,
                output_shape=None,
                error=err_msg,
                params=reducer.get_params(),
            )

        results.append(result)

    return ComparisonReport(results=results)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

_SHORTHAND_MAP: Dict[str, str] = {
    "pca": "dimkit.reducers.pca.PCAReducer",
    "svd": "dimkit.reducers.truncated_svd.TruncatedSVDReducer",
    "fa": "dimkit.reducers.factor_analysis.FactorAnalysisReducer",
    "ica": "dimkit.reducers.fastica.FastICAReducer",
    "kpca": "dimkit.reducers.kernel_pca.KernelPCAReducer",
    "nmf": "dimkit.reducers.nmf.NMFReducer",
    "tsne": "dimkit.reducers.tsne.TSNEReducer",
    "umap": "dimkit.reducers.umap_reducer.UMAPReducer",
    "isomap": "dimkit.reducers.isomap.IsomapReducer",
    "lle": "dimkit.reducers.lle.LLEReducer",
    "mds": "dimkit.reducers.mds.MDSReducer",
    "spectral": "dimkit.reducers.spectral.SpectralReducer",
    "autoencoder": "dimkit.reducers.autoencoder.AutoencoderReducer",
    "vae": "dimkit.reducers.vae.VAEReducer",
    "phate": "dimkit.reducers.phate.PHATEReducer",
}


def _resolve_reducers(
    reducers: List[Union[BaseReducer, str]],
    n_components: int,
    random_state: int,
) -> List[BaseReducer]:
    import importlib  # noqa: PLC0415

    resolved: List[BaseReducer] = []
    for r in reducers:
        if isinstance(r, BaseReducer):
            resolved.append(r)
        elif isinstance(r, str):
            key = r.lower()
            if key not in _SHORTHAND_MAP:
                raise ValueError(
                    f"Unknown reducer shorthand '{r}'. "
                    f"Valid keys: {sorted(_SHORTHAND_MAP)}"
                )
            module_path, cls_name = _SHORTHAND_MAP[key].rsplit(".", 1)
            module = importlib.import_module(module_path)
            cls = getattr(module, cls_name)
            resolved.append(cls(n_components=n_components, random_state=random_state))
        else:
            raise TypeError(
                f"Expected a BaseReducer instance or string shorthand, "
                f"got {type(r).__name__}."
            )
    return resolved


def _generate_notes(reducer: BaseReducer) -> List[str]:
    notes: List[str] = []
    if not reducer.deterministic:
        notes.append("Stochastic — results vary without fixed random_state.")
    if not reducer.supports_transform:
        notes.append("transform() on new data is not supported.")
    if not reducer.supports_explained_variance:
        notes.append("Explained variance not available for this method.")
    return notes
