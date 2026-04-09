"""
Example 1 — Basic usage: PCA on the Iris dataset.

Run:
    python examples/basic_usage.py
"""
import numpy as np
from sklearn.preprocessing import StandardScaler

from dimkit import PCAReducer
from dimkit.datasets import load_iris
from dimkit.visualization import plot_cumulative_variance, plot_embedding, plot_scree

# ── 1. Load data ──────────────────────────────────────────────────────────────
X, y, feature_names = load_iris()
print(f"Dataset: {X.shape[0]} samples, {X.shape[1]} features")
print(f"Features: {feature_names}")
print(f"Classes:  {np.unique(y)}\n")

# ── 2. Scale ──────────────────────────────────────────────────────────────────
X_scaled = StandardScaler().fit_transform(X)

# ── 3. Fit a PCA reducer with enough components to inspect variance ───────────
pca_full = PCAReducer(n_components=4)
pca_full.fit(X_scaled)

print("Explained variance ratio (all 4 components):")
for i, evr in enumerate(pca_full.explained_variance_ratio_, 1):
    print(f"  PC{i}: {evr:.3f} ({evr * 100:.1f}%)")
print(f"  Total: {pca_full.explained_variance_ratio_.sum():.3f}\n")

# ── 4. Reduce to 2D for visualization ─────────────────────────────────────────
pca_2d = PCAReducer(n_components=2)
X_2d = pca_2d.fit_transform(X_scaled)

print(f"Embedding shape: {X_2d.shape}")
print(f"2-component EVR: {pca_2d.explained_variance_ratio_.sum():.3f}\n")

# ── 5. Evaluation metrics ─────────────────────────────────────────────────────
metrics = pca_2d.get_evaluation_metrics(X_scaled, X_2d)
print("Evaluation metrics:")
for k, v in metrics.items():
    print(f"  {k}: {v}")
print()

# ── 6. Summary ────────────────────────────────────────────────────────────────
print("Reducer summary:")
for k, v in pca_2d.summary().items():
    print(f"  {k}: {v}")
print()

# ── 7. Interpretation ─────────────────────────────────────────────────────────
print(pca_2d.get_interpretation())
print()

# ── 8. Visualize ──────────────────────────────────────────────────────────────
import matplotlib
matplotlib.use("Agg")  # non-interactive for script execution

import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

plot_embedding(X_2d, labels=y, title="PCA — Iris (2D)", ax=axes[0])
plot_scree(pca_full, ax=axes[1])

plt.tight_layout()
plt.savefig("examples/pca_iris.png", dpi=150, bbox_inches="tight")
print("Plot saved to examples/pca_iris.png")

# ── 9. Out-of-sample transform ───────────────────────────────────────────────
X_new = np.array([[5.1, 3.5, 1.4, 0.2]])  # a new iris measurement
X_new_scaled = StandardScaler().fit(X_scaled).transform(X_new)
X_new_2d = pca_2d.transform(X_new_scaled)
print(f"\nNew sample {X_new} projected to: {X_new_2d}")
