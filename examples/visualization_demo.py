"""
Example 3 — Visualization utilities: scree, cumulative variance, 3D, comparison.

Run:
    python examples/visualization_demo.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.preprocessing import StandardScaler

from dimkit import PCAReducer, TruncatedSVDReducer
from dimkit.datasets import load_iris, make_swiss_roll
from dimkit.visualization import (
    plot_cumulative_variance,
    plot_embedding,
    plot_embedding_3d,
    plot_scree,
)

# ── Iris: scree and cumulative variance ───────────────────────────────────────
X_iris, y_iris, _ = load_iris()
X_iris_sc = StandardScaler().fit_transform(X_iris)

pca_full = PCAReducer(n_components=4)
pca_full.fit(X_iris_sc)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
plot_scree(pca_full, ax=axes[0])
plot_cumulative_variance(pca_full, ax=axes[1], threshold=0.95)
plt.tight_layout()
plt.savefig("examples/iris_scree.png", dpi=150, bbox_inches="tight")
print("Saved: examples/iris_scree.png")

# ── Swiss roll: compare PCA (fails to unfold) vs. Isomap (succeeds) ──────────
from dimkit import IsomapReducer

X_roll, t_roll, _ = make_swiss_roll(n_samples=600, noise=0.05)
X_roll_sc = StandardScaler().fit_transform(X_roll)

pca_roll = PCAReducer(n_components=2)
X_pca_roll = pca_roll.fit_transform(X_roll_sc)

iso_roll = IsomapReducer(n_components=2, n_neighbors=12)
X_iso_roll = iso_roll.fit_transform(X_roll_sc)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
plot_embedding(X_pca_roll, labels=(t_roll * 10).astype(int) % 10,
               title="PCA — Swiss Roll (fails to unfold)", ax=axes[0], cmap="viridis")
plot_embedding(X_iso_roll, labels=(t_roll * 10).astype(int) % 10,
               title="Isomap — Swiss Roll (unfolds correctly)", ax=axes[1], cmap="viridis")
plt.tight_layout()
plt.savefig("examples/swiss_roll_comparison.png", dpi=150, bbox_inches="tight")
print("Saved: examples/swiss_roll_comparison.png")

# ── 3D embedding plot ─────────────────────────────────────────────────────────
pca_3d = PCAReducer(n_components=3)
X_iris_3d = pca_3d.fit_transform(X_iris_sc)

ax3d = plot_embedding_3d(
    X_iris_3d,
    labels=y_iris,
    title="PCA — Iris (3D)",
    save_path="examples/iris_3d.png",
)
print("Saved: examples/iris_3d.png")

# ── TruncatedSVD on synthetic sparse-like data ────────────────────────────────
from dimkit.datasets import make_blobs

X_blobs, y_blobs, _ = make_blobs(n_samples=300, n_features=50, n_centers=5)
X_blobs_sc = StandardScaler().fit_transform(X_blobs)

svd = TruncatedSVDReducer(n_components=10)
svd.fit(X_blobs_sc)

fig, ax = plt.subplots(figsize=(8, 4))
plot_cumulative_variance(svd, ax=ax, threshold=0.90)
plt.tight_layout()
plt.savefig("examples/svd_cumulative_variance.png", dpi=150, bbox_inches="tight")
print("Saved: examples/svd_cumulative_variance.png")

print("\nAll visualization examples complete.")
