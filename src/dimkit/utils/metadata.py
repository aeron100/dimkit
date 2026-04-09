"""
Static method metadata registry.

Provides structured descriptions of each supported reducer method, used by
the recommender and reporting modules.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass(frozen=True)
class MethodMetadata:
    """Structured documentation for a single reduction method.

    Attributes
    ----------
    name : str
        Method name (e.g. "PCA").
    family : str
        Broad family: "linear" or "manifold" or "deep".
    linearity : str
        "linear" or "nonlinear".
    deterministic : bool
    supports_transform : bool
        Whether out-of-sample projection is supported.
    supports_explained_variance : bool
    scalability : str
        "high", "medium", or "low".
    best_for : list[str]
        Short phrases describing ideal use-cases.
    avoid_when : list[str]
        Short phrases describing situations to avoid.
    cautions : list[str]
        Common misuse warnings.
    """

    name: str
    family: str
    linearity: str
    deterministic: bool
    supports_transform: bool
    supports_explained_variance: bool
    scalability: str
    best_for: List[str] = field(default_factory=list)
    avoid_when: List[str] = field(default_factory=list)
    cautions: List[str] = field(default_factory=list)


# Registry — accessed by recommender and reporting modules
METHOD_REGISTRY: dict[str, MethodMetadata] = {
    "pca": MethodMetadata(
        name="PCA",
        family="linear",
        linearity="linear",
        deterministic=True,
        supports_transform=True,
        supports_explained_variance=True,
        scalability="high",
        best_for=[
            "first-pass EDA on continuous numeric data",
            "noise reduction before modeling",
            "preprocessing before clustering or classification",
            "interpretable components needed",
            "large datasets",
        ],
        avoid_when=[
            "data has strong nonlinear structure",
            "local cluster separation matters more than global variance",
        ],
        cautions=[
            "EVR measures linear variance, not semantic meaning",
            "sensitive to outliers",
        ],
    ),
    "truncated_svd": MethodMetadata(
        name="TruncatedSVD",
        family="linear",
        linearity="linear",
        deterministic=True,
        supports_transform=True,
        supports_explained_variance=True,
        scalability="high",
        best_for=[
            "sparse matrices (e.g. TF-IDF, bag-of-words)",
            "very high-dimensional data",
            "when PCA centering is too expensive",
        ],
        avoid_when=[
            "dense data with nonlinear structure",
        ],
        cautions=[
            "components are not mean-centred — results differ from PCA",
        ],
    ),
    "factor_analysis": MethodMetadata(
        name="FactorAnalysis",
        family="linear",
        linearity="linear",
        deterministic=True,
        supports_transform=True,
        supports_explained_variance=False,
        scalability="medium",
        best_for=[
            "when latent factors are assumed to generate observed features",
            "psychometrics, survey analysis",
        ],
        avoid_when=[
            "data has no meaningful latent factor structure",
        ],
        cautions=[
            "different conceptual model from PCA — components not orthogonal by default",
        ],
    ),
    "fastica": MethodMetadata(
        name="FastICA",
        family="linear",
        linearity="linear",
        deterministic=False,
        supports_transform=True,
        supports_explained_variance=False,
        scalability="medium",
        best_for=[
            "blind source separation (e.g. EEG, audio)",
            "when statistical independence matters more than variance",
        ],
        avoid_when=[
            "general dimensionality reduction — use PCA instead",
        ],
        cautions=[
            "stochastic: fix random_state for reproducibility",
            "component ordering is arbitrary",
        ],
    ),
    "tsne": MethodMetadata(
        name="t-SNE",
        family="manifold",
        linearity="nonlinear",
        deterministic=False,
        supports_transform=False,
        supports_explained_variance=False,
        scalability="low",
        best_for=[
            "2D or 3D visualization of high-dimensional data",
            "revealing local cluster structure",
        ],
        avoid_when=[
            "large datasets (>50k samples) — very slow",
            "out-of-sample projection needed",
            "preserving global distances",
        ],
        cautions=[
            "cluster sizes and inter-cluster distances in t-SNE plots are NOT meaningful",
            "stochastic: always set random_state",
            "perplexity strongly affects visual output",
        ],
    ),
    "umap": MethodMetadata(
        name="UMAP",
        family="manifold",
        linearity="nonlinear",
        deterministic=False,
        supports_transform=True,
        supports_explained_variance=False,
        scalability="high",
        best_for=[
            "scalable manifold-style visualization",
            "large datasets",
            "when global topology should be roughly preserved",
            "out-of-sample projection needed",
        ],
        avoid_when=[
            "strict reproducibility required without seeding",
        ],
        cautions=[
            "stochastic: set random_state",
            "n_neighbors controls local/global balance — tune carefully",
            "global distances more meaningful than t-SNE but still approximate",
        ],
    ),
    "isomap": MethodMetadata(
        name="Isomap",
        family="manifold",
        linearity="nonlinear",
        deterministic=True,
        supports_transform=True,
        supports_explained_variance=False,
        scalability="medium",
        best_for=[
            "data lying on a smooth manifold (e.g. Swiss roll, faces)",
            "when geodesic/manifold distances matter",
        ],
        avoid_when=[
            "noisy data — geodesic paths break under noise",
            "disconnected datasets",
            "very large datasets",
        ],
        cautions=[
            "sensitive to n_neighbors: too low fragments the graph, too high short-circuits",
        ],
    ),
    "lle": MethodMetadata(
        name="LLE",
        family="manifold",
        linearity="nonlinear",
        deterministic=True,
        supports_transform=True,
        supports_explained_variance=False,
        scalability="medium",
        best_for=[
            "tightly sampled smooth manifolds",
            "when local linear relationships are meaningful",
        ],
        avoid_when=[
            "noisy or sparse data",
            "data not on a smooth manifold",
        ],
        cautions=[
            "sensitive to neighborhood size",
            "hessian/ltsa variants may fail with small neighborhoods",
        ],
    ),
    "mds": MethodMetadata(
        name="MDS",
        family="manifold",
        linearity="nonlinear",
        deterministic=False,
        supports_transform=False,
        supports_explained_variance=False,
        scalability="low",
        best_for=[
            "preserving pairwise distance relationships",
            "when you already have a dissimilarity matrix",
        ],
        avoid_when=[
            "large datasets (O(n²) memory)",
            "out-of-sample projection needed",
        ],
        cautions=[
            "stochastic variant needs random_state",
            "stress score is useful for comparing fit quality",
        ],
    ),
    "spectral": MethodMetadata(
        name="SpectralEmbedding",
        family="manifold",
        linearity="nonlinear",
        deterministic=False,
        supports_transform=False,
        supports_explained_variance=False,
        scalability="medium",
        best_for=[
            "graph-based data",
            "pre-processing before spectral clustering",
        ],
        avoid_when=[
            "out-of-sample projection needed",
            "data without clear manifold structure",
        ],
        cautions=[
            "stochastic: set random_state",
        ],
    ),
    "autoencoder": MethodMetadata(
        name="Autoencoder",
        family="deep",
        linearity="nonlinear",
        deterministic=False,
        supports_transform=True,
        supports_explained_variance=False,
        scalability="high",
        best_for=[
            "large datasets with complex nonlinear structure",
            "when reconstruction matters",
            "when GPU acceleration is available",
        ],
        avoid_when=[
            "small datasets — underfitting risk",
            "quick exploratory analysis — slow to train",
        ],
        cautions=[
            "requires careful tuning (hidden dim, epochs, learning rate)",
            "stochastic weight initialisation: set random seed",
            "not interpretable",
        ],
    ),
}


def get_method_metadata(method_key: str) -> MethodMetadata:
    """Look up metadata for a reducer by its registry key.

    Parameters
    ----------
    method_key:
        Registry key (e.g. ``"pca"``, ``"tsne"``).

    Returns
    -------
    ``MethodMetadata`` instance.

    Raises
    ------
    KeyError
        If the key is not found in the registry.
    """
    key = method_key.lower()
    if key not in METHOD_REGISTRY:
        raise KeyError(
            f"No metadata found for method '{method_key}'. "
            f"Available keys: {sorted(METHOD_REGISTRY)}"
        )
    return METHOD_REGISTRY[key]
