"""
Rules-based reducer recommender.

Provides practical guidance for choosing a dimensionality reduction method
based on the user's stated goal and dataset characteristics.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple


@dataclass
class Recommendation:
    """A recommendation produced by :func:`recommend_reducer`.

    Attributes
    ----------
    primary:
        The recommended method name.
    alternatives:
        Other methods worth considering, in order of preference.
    reasoning:
        Plain-English explanation of the recommendation.
    cautions:
        Specific warnings to keep in mind.
    install_hint:
        Optional installation note if the recommended method needs extras.
    """

    primary: str
    alternatives: List[str]
    reasoning: str
    cautions: List[str] = field(default_factory=list)
    install_hint: Optional[str] = None

    def __str__(self) -> str:
        lines = [
            f"Recommendation: {self.primary}",
            f"Alternatives:   {', '.join(self.alternatives) if self.alternatives else 'none'}",
            "",
            "Reasoning:",
            f"  {self.reasoning}",
        ]
        if self.cautions:
            lines += ["", "Cautions:"] + [f"  - {c}" for c in self.cautions]
        if self.install_hint:
            lines += ["", f"Install: {self.install_hint}"]
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Rule table
# ---------------------------------------------------------------------------

# Each entry: (condition_fn, primary, alternatives, reasoning, cautions, install_hint)
# condition_fn receives the kwargs dict from recommend_reducer and returns True if the rule fires.
_RULES: List[Tuple] = [
    # --- Visualization goals ---
    (
        lambda g, sp, n, interp, **_: g == "visualization" and n <= 50_000 and not sp,
        "UMAP",
        ["t-SNE", "PCA"],
        (
            "UMAP produces visually strong 2D/3D embeddings, is faster than t-SNE "
            "for medium-to-large datasets, and preserves approximate global structure "
            "better than t-SNE. PCA is a useful quick baseline."
        ),
        [
            "UMAP is stochastic — set random_state.",
            "t-SNE cluster sizes and inter-cluster distances are not interpretable.",
        ],
        "pip install dimkit[umap]",
    ),
    (
        lambda g, sp, n, interp, **_: g == "visualization" and n > 50_000,
        "UMAP",
        ["PCA"],
        (
            "For very large datasets (>50k samples), UMAP is the practical choice for "
            "visualization. t-SNE becomes prohibitively slow. PCA can serve as a fast "
            "linear baseline."
        ),
        [
            "Consider running PCA first (e.g. to 50 dims) to speed up UMAP.",
        ],
        "pip install dimkit[umap]",
    ),
    # --- Preprocessing before clustering / classification ---
    (
        lambda g, sp, n, interp, **_: g in ("clustering", "preprocessing", "classification"),
        "PCA",
        ["TruncatedSVD", "UMAP"],
        (
            "PCA is the standard preprocessing step before clustering and classification. "
            "It is deterministic, fast, interpretable, and supports out-of-sample transform "
            "on validation/test sets. TruncatedSVD is preferable for sparse data. "
            "UMAP can improve cluster separability but is not deterministic."
        ),
        [
            "Scale your data before PCA (StandardScaler recommended).",
            "UMAP embeddings are not guaranteed stable across runs without seeding.",
        ],
        None,
    ),
    # --- Sparse data ---
    (
        lambda g, sp, n, interp, **_: sp,
        "TruncatedSVD",
        ["PCA"],
        (
            "TruncatedSVD (Latent Semantic Analysis) works directly on sparse matrices "
            "without centring the data, preserving sparsity. PCA can also work if the "
            "matrix is first converted to dense."
        ),
        [
            "TruncatedSVD components differ from PCA because data is not mean-centred.",
        ],
        None,
    ),
    # --- Interpretability needed ---
    (
        lambda g, sp, n, interp, **_: interp,
        "PCA",
        ["FactorAnalysis"],
        (
            "PCA provides the most interpretable output through component loadings "
            "that map back to original features, and explained variance ratios that "
            "quantify how much information is retained. Factor Analysis is appropriate "
            "when a latent factor model is conceptually meaningful."
        ),
        [
            "Explained variance is a linear measure — it does not capture nonlinear structure.",
        ],
        None,
    ),
    # --- Manifold / geodesic structure ---
    (
        lambda g, sp, n, interp, **_: g == "manifold",
        "Isomap",
        ["LLE", "UMAP"],
        (
            "Isomap captures geodesic distances along the data manifold, which is "
            "the right choice when the data lies on a smooth nonlinear manifold. "
            "LLE preserves local linear structure. UMAP is a practical alternative "
            "that scales better."
        ),
        [
            "Isomap is sensitive to noise — geodesic paths can break under noisy data.",
            "n_neighbors is a critical hyperparameter for both Isomap and LLE.",
        ],
        "pip install dimkit[umap]  # for UMAP alternative",
    ),
    # --- Source separation ---
    (
        lambda g, sp, n, interp, **_: g == "source_separation",
        "FastICA",
        ["PCA"],
        (
            "FastICA (Independent Component Analysis) is designed specifically for "
            "blind source separation — recovering statistically independent signals "
            "from observed mixtures (e.g. EEG, audio)."
        ),
        [
            "ICA component ordering and sign are arbitrary.",
            "ICA is not suitable for general dimensionality reduction.",
        ],
        None,
    ),
    # --- Default fallback ---
    (
        lambda **_: True,
        "PCA",
        ["UMAP", "t-SNE"],
        (
            "PCA is the safest default starting point. It is fast, deterministic, "
            "interpretable, and works well for most structured numerical datasets. "
            "Follow up with UMAP or t-SNE if nonlinear structure is important."
        ),
        [
            "Scale your features before applying PCA.",
        ],
        None,
    ),
]


def recommend_reducer(
    goal: str = "visualization",
    data_shape: Optional[Tuple[int, int]] = None,
    sparse: bool = False,
    interpretability_needed: bool = False,
) -> Recommendation:
    """Return a practical recommendation for which reducer to use.

    Parameters
    ----------
    goal:
        What you want to achieve. Recognised values:

        - ``"visualization"`` — produce a 2D/3D plot.
        - ``"preprocessing"`` — reduce dimensions before clustering/classification.
        - ``"clustering"`` — same as ``"preprocessing"``.
        - ``"classification"`` — same as ``"preprocessing"``.
        - ``"manifold"`` — preserve geodesic/manifold structure.
        - ``"source_separation"`` — recover independent signal sources.
    data_shape:
        ``(n_samples, n_features)`` tuple. Used to assess scalability needs.
        If ``None``, assumes a medium-sized dataset.
    sparse:
        Whether the input matrix is sparse (e.g. TF-IDF).
    interpretability_needed:
        If True, prioritise methods with interpretable components.

    Returns
    -------
    :class:`Recommendation`

    Examples
    --------
    >>> from dimkit.compare import recommend_reducer
    >>> rec = recommend_reducer(goal="visualization", data_shape=(10000, 50))
    >>> print(rec)
    """
    n_samples = data_shape[0] if data_shape else 1_000

    kwargs = dict(
        g=goal.lower(),
        sp=sparse,
        n=n_samples,
        interp=interpretability_needed,
    )

    for rule in _RULES:
        cond_fn, primary, alts, reasoning, cautions, install_hint = rule
        try:
            fires = cond_fn(**kwargs)
        except Exception:
            fires = False
        if fires:
            return Recommendation(
                primary=primary,
                alternatives=alts,
                reasoning=reasoning,
                cautions=cautions,
                install_hint=install_hint,
            )

    # Should never reach here due to the always-true fallback, but satisfies type checkers
    return Recommendation(
        primary="PCA",
        alternatives=[],
        reasoning="Default recommendation.",
    )
