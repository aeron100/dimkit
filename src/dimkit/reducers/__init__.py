"""Reducer subpackage — all dimensionality reduction classes."""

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

# Optional — import only if dependency is available
try:
    from dimkit.reducers.umap_reducer import UMAPReducer

    _UMAP_AVAILABLE = True
except Exception:
    _UMAP_AVAILABLE = False

try:
    from dimkit.reducers.autoencoder import AutoencoderReducer

    _AUTOENCODER_AVAILABLE = True
except Exception:
    _AUTOENCODER_AVAILABLE = False

try:
    from dimkit.reducers.vae import VAEReducer

    _VAE_AVAILABLE = True
except Exception:
    _VAE_AVAILABLE = False

try:
    from dimkit.reducers.phate import PHATEReducer

    _PHATE_AVAILABLE = True
except Exception:
    _PHATE_AVAILABLE = False


__all__ = [
    "PCAReducer",
    "TruncatedSVDReducer",
    "FactorAnalysisReducer",
    "FastICAReducer",
    "KernelPCAReducer",
    "NMFReducer",
    "TSNEReducer",
    "IsomapReducer",
    "LLEReducer",
    "MDSReducer",
    "SpectralReducer",
    "UMAPReducer",
    "AutoencoderReducer",
    "VAEReducer",
    "PHATEReducer",
]
