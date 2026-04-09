"""
dimkit — a unified dimensionality reduction toolkit.

Quick start::

    from dimkit import PCAReducer, TSNEReducer, KernelPCAReducer, NMFReducer
    from dimkit.compare import compare_reducers, recommend_reducer
    from dimkit.visualization import plot_embedding
    from dimkit.tuning import ParameterSweep, sweep_param
    from dimkit.datasets import load_csv, load_dataframe

    reducer = PCAReducer(n_components=2)
    X_2d = reducer.fit_transform(X)

    report = compare_reducers(X, ["pca", "tsne", "isomap"])
    print(report.summary())
"""
from __future__ import annotations

__version__ = "0.2.0"
__author__ = "dimkit contributors"

from dimkit.base import BaseReducer
from dimkit.exceptions import (
    DimkitError,
    MissingDependencyError,
    NotFittedError,
    TransformNotSupportedError,
    ValidationError,
)
from dimkit.reducers.factor_analysis import FactorAnalysisReducer
from dimkit.reducers.fastica import FastICAReducer
from dimkit.reducers.isomap import IsomapReducer
from dimkit.reducers.kernel_pca import KernelPCAReducer
from dimkit.reducers.lle import LLEReducer
from dimkit.reducers.mds import MDSReducer
from dimkit.reducers.nmf import NMFReducer
from dimkit.reducers.pca import PCAReducer
from dimkit.reducers.spectral import SpectralReducer
from dimkit.reducers.truncated_svd import TruncatedSVDReducer
from dimkit.reducers.tsne import TSNEReducer

# Optional extras
_optional: list[str] = []

try:
    from dimkit.reducers.umap_reducer import UMAPReducer

    _optional.append("UMAPReducer")
except Exception:
    pass

try:
    from dimkit.reducers.autoencoder import AutoencoderReducer

    _optional.append("AutoencoderReducer")
except Exception:
    pass

try:
    from dimkit.reducers.vae import VAEReducer

    _optional.append("VAEReducer")
except Exception:
    pass

try:
    from dimkit.reducers.phate import PHATEReducer

    _optional.append("PHATEReducer")
except Exception:
    pass

__all__ = [
    # Base
    "BaseReducer",
    # Exceptions
    "DimkitError",
    "NotFittedError",
    "TransformNotSupportedError",
    "MissingDependencyError",
    "ValidationError",
    # Linear reducers
    "PCAReducer",
    "TruncatedSVDReducer",
    "FactorAnalysisReducer",
    "FastICAReducer",
    "KernelPCAReducer",
    "NMFReducer",
    # Manifold reducers
    "TSNEReducer",
    "IsomapReducer",
    "LLEReducer",
    "MDSReducer",
    "SpectralReducer",
    # Optional
    *_optional,
]
