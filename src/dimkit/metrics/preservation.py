"""
Neighbourhood and structure preservation metrics.

These metrics assess how well a low-dimensional embedding preserves the
structure of the original high-dimensional space.
"""
from __future__ import annotations

from typing import Optional

import numpy as np


def trustworthiness(
    X: np.ndarray,
    X_embedded: np.ndarray,
    n_neighbors: int = 5,
) -> float:
    """Compute the trustworthiness of an embedding.

    Trustworthiness quantifies whether nearest neighbours in the embedding
    were also near in the original space. A score of 1.0 is perfect; a score
    below 0.9 is typically considered poor.

    Uses :func:`sklearn.manifold.trustworthiness` internally.

    Parameters
    ----------
    X:
        Original data, shape ``(n_samples, n_features)``.
    X_embedded:
        Embedded data, shape ``(n_samples, n_components)``.
    n_neighbors:
        Number of neighbours to consider.

    Returns
    -------
    float in [0, 1].

    Notes
    -----
    - Trustworthiness is asymmetric: it penalises false neighbours in the
      embedding that are not true neighbours in the original space.
    - Complement it with *continuity* for a full picture; this module
      provides :func:`continuity` for that purpose.
    """
    from sklearn.manifold import trustworthiness as sk_trust

    return float(sk_trust(X, X_embedded, n_neighbors=n_neighbors))


def continuity(
    X: np.ndarray,
    X_embedded: np.ndarray,
    n_neighbors: int = 5,
) -> float:
    """Compute the continuity of an embedding.

    Continuity penalises true neighbours in the original space that are no
    longer neighbours in the embedding (i.e. tears in the manifold). Together
    with trustworthiness, it gives a balanced view of local preservation.

    Parameters
    ----------
    X:
        Original data, shape ``(n_samples, n_features)``.
    X_embedded:
        Embedded data, shape ``(n_samples, n_components)``.
    n_neighbors:
        Number of neighbours to consider.

    Returns
    -------
    float in [0, 1] (1 = perfect continuity).
    """
    # Continuity is trustworthiness with args swapped
    from sklearn.manifold import trustworthiness as sk_trust

    return float(sk_trust(X_embedded, X, n_neighbors=n_neighbors))


def pairwise_distance_correlation(
    X: np.ndarray,
    X_embedded: np.ndarray,
    sample_size: Optional[int] = 1000,
    random_state: int = 42,
) -> float:
    """Pearson correlation between pairwise distances in original and embedded space.

    A value close to 1.0 means global distance structure is well preserved.
    t-SNE typically scores poorly on this metric because it is optimised for
    local structure.

    Parameters
    ----------
    X:
        Original data.
    X_embedded:
        Embedded data.
    sample_size:
        If ``n_samples > sample_size``, subsample to keep computation
        tractable. ``None`` uses all samples (may be slow for large datasets).
    random_state:
        Seed for subsampling.

    Returns
    -------
    Pearson correlation coefficient (float).
    """
    from scipy.spatial.distance import pdist

    n = X.shape[0]
    if sample_size is not None and n > sample_size:
        rng = np.random.default_rng(random_state)
        idx = rng.choice(n, size=sample_size, replace=False)
        X = X[idx]
        X_embedded = X_embedded[idx]

    d_orig = pdist(X, metric="euclidean")
    d_emb = pdist(X_embedded, metric="euclidean")

    # Pearson r via numpy to avoid scipy stats dependency
    mu_o, mu_e = d_orig.mean(), d_emb.mean()
    numerator = float(((d_orig - mu_o) * (d_emb - mu_e)).sum())
    denom = float(
        np.sqrt(((d_orig - mu_o) ** 2).sum())
        * np.sqrt(((d_emb - mu_e) ** 2).sum())
    )
    if denom == 0.0:
        return 0.0
    return numerator / denom
