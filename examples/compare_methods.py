"""
Example 2 — Compare PCA, t-SNE, Isomap, and LLE on the Digits dataset.

Run:
    python examples/compare_methods.py
"""
import matplotlib
matplotlib.use("Agg")

from sklearn.preprocessing import StandardScaler

from dimkit import IsomapReducer, LLEReducer, PCAReducer, TSNEReducer
from dimkit.compare import compare_reducers, recommend_reducer
from dimkit.datasets import load_digits
from dimkit.visualization import plot_comparison

# ── 1. Load and scale ─────────────────────────────────────────────────────────
X, y, _ = load_digits(n_class=5)  # use 5 classes for clarity
X_scaled = StandardScaler().fit_transform(X)
print(f"Dataset: {X_scaled.shape} — {len(set(y))} digit classes\n")

# ── 2. Get a recommendation ───────────────────────────────────────────────────
print("=" * 50)
print("RECOMMENDATION for visualization:")
print("=" * 50)
rec = recommend_reducer(goal="visualization", data_shape=X_scaled.shape)
print(rec)
print()

# ── 3. Define reducers ────────────────────────────────────────────────────────
reducers = [
    PCAReducer(n_components=2),
    TSNEReducer(n_components=2, perplexity=30, max_iter=500, random_state=42),
    IsomapReducer(n_components=2, n_neighbors=10),
    LLEReducer(n_components=2, n_neighbors=12),
]

# ── 4. Compare ────────────────────────────────────────────────────────────────
print("=" * 50)
print("RUNNING COMPARISON")
print("=" * 50)
report = compare_reducers(
    X_scaled,
    reducers,
    compute_trustworthiness=True,
    trustworthiness_neighbors=10,
    verbose=True,
)
print()

# ── 5. Print summary table ───────────────────────────────────────────────────
print("=" * 50)
print("SUMMARY TABLE")
print("=" * 50)
try:
    df = report.summary()
    print(df.to_string(index=False))
except ImportError:
    for r in report.results:
        print(r.to_dict())
print()

# ── 6. Highlights ─────────────────────────────────────────────────────────────
fastest = report.fastest()
best_trust = report.best_trustworthiness()
print(f"Fastest reducer:              {fastest.reducer_name} ({fastest.runtime_sec:.3f}s)")
if best_trust:
    print(f"Best trustworthiness:         {best_trust.reducer_name} ({best_trust.trustworthiness_score:.4f})")

# ── 7. Print notes / warnings for each method ─────────────────────────────────
print()
print("Method notes:")
for r in report.results:
    if r.notes:
        print(f"  {r.reducer_name}:")
        for note in r.notes:
            print(f"    - {note}")

# ── 8. Side-by-side visualization ────────────────────────────────────────────
print()
fig = plot_comparison(report.results, labels=y, figsize_per=(4, 3.5))
fig.savefig("examples/comparison_digits.png", dpi=150, bbox_inches="tight")
print("Comparison plot saved to examples/comparison_digits.png")

# ── 9. Demonstrate unsupported transform ─────────────────────────────────────
print()
print("=" * 50)
print("UNSUPPORTED TRANSFORM BEHAVIOUR")
print("=" * 50)
from dimkit.exceptions import TransformNotSupportedError

tsne = TSNEReducer(n_components=2, max_iter=250, perplexity=20, random_state=42)
tsne.fit_transform(X_scaled[:50])
try:
    tsne.transform(X_scaled[:5])
except TransformNotSupportedError as e:
    print(f"Caught expected error:\n  {e}")
