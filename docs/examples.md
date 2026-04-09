# Practical Examples

A collection of worked examples covering common use cases.

---

## 1. Basic PCA on Iris

```python
import numpy as np
from sklearn.preprocessing import StandardScaler
from dimkit import PCAReducer
from dimkit.datasets import load_iris

X, y, feature_names = load_iris()
X_scaled = StandardScaler().fit_transform(X)

reducer = PCAReducer(n_components=2)
X_2d = reducer.fit_transform(X_scaled)

print(f"Shape: {X_2d.shape}")
print(f"EVR:   {reducer.explained_variance_ratio_}")
```

---

## 2. Visualise an embedding

```python
from dimkit.visualization import plot_embedding

ax = plot_embedding(X_2d, labels=y, title="PCA — Iris")
ax.get_figure().savefig("pca_iris.png", dpi=150, bbox_inches="tight")
```

---

## 3. Scree plot and cumulative variance

```python
from dimkit.visualization import plot_scree, plot_cumulative_variance
import matplotlib.pyplot as plt

pca_full = PCAReducer(n_components=4)
pca_full.fit(X_scaled)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
plot_scree(pca_full, ax=axes[0])
plot_cumulative_variance(pca_full, ax=axes[1], threshold=0.95)
plt.tight_layout()
```

---

## 4. Out-of-sample transform (PCA, UMAP, Isomap)

```python
from dimkit import PCAReducer
from sklearn.preprocessing import StandardScaler

X_train = X_scaled[:100]
X_test  = X_scaled[100:]

reducer = PCAReducer(n_components=2)
reducer.fit(X_train)

X_train_2d = reducer.transform(X_train)
X_test_2d  = reducer.transform(X_test)   # works — PCA supports this
```

---

## 5. t-SNE — correct and incorrect usage

```python
from dimkit import TSNEReducer
from dimkit.exceptions import TransformNotSupportedError

# CORRECT — use fit_transform on the full dataset
reducer = TSNEReducer(n_components=2, perplexity=30, random_state=42)
X_2d = reducer.fit_transform(X_scaled)

# INCORRECT — t-SNE does not support projecting new data
try:
    reducer.transform(X_scaled[:5])
except TransformNotSupportedError as e:
    print(e)
    # Use UMAPReducer instead if you need out-of-sample projection
```

---

## 6. Compare multiple reducers

```python
from dimkit import PCAReducer, TSNEReducer, IsomapReducer
from dimkit.compare import compare_reducers
from sklearn.preprocessing import StandardScaler
from dimkit.datasets import load_digits

X, y, _ = load_digits(n_class=5)
X_scaled = StandardScaler().fit_transform(X)

report = compare_reducers(
    X_scaled,
    reducers=[
        PCAReducer(n_components=2),
        TSNEReducer(n_components=2, perplexity=30, n_iter=500, random_state=42),
        IsomapReducer(n_components=2, n_neighbors=10),
    ],
    compute_trustworthiness=True,
)

print(report.summary())
print(f"Fastest: {report.fastest().reducer_name}")
print(f"Best trustworthiness: {report.best_trustworthiness().reducer_name}")
```

---

## 7. Side-by-side comparison plot

```python
from dimkit.visualization import plot_comparison

fig = plot_comparison(report.results, labels=y)
fig.savefig("comparison.png", dpi=150, bbox_inches="tight")
```

---

## 8. Get a recommendation

```python
from dimkit.compare import recommend_reducer

rec = recommend_reducer(
    goal="visualization",
    data_shape=(5000, 100),
    sparse=False,
    interpretability_needed=False,
)
print(rec)
```

---

## 9. TruncatedSVD for sparse/high-dimensional data

```python
from dimkit import TruncatedSVDReducer
from dimkit.datasets import make_blobs

X, y, _ = make_blobs(n_samples=500, n_features=200, n_centers=6)
# No StandardScaler needed — SVD works without centering

reducer = TruncatedSVDReducer(n_components=10)
X_reduced = reducer.fit_transform(X)
print(f"Total EVR: {reducer.explained_variance_ratio_.sum():.3f}")
```

---

## 10. Swiss roll — PCA vs Isomap

```python
from dimkit import PCAReducer, IsomapReducer
from dimkit.datasets import make_swiss_roll
from dimkit.visualization import plot_embedding
import matplotlib.pyplot as plt

X, t, _ = make_swiss_roll(n_samples=800, noise=0.05)

pca = PCAReducer(n_components=2)
iso = IsomapReducer(n_components=2, n_neighbors=12)

X_pca = pca.fit_transform(X)
X_iso = iso.fit_transform(X)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
plot_embedding(X_pca, labels=(t * 5).astype(int), title="PCA (fails to unfold)", ax=axes[0], cmap="viridis")
plot_embedding(X_iso, labels=(t * 5).astype(int), title="Isomap (unfolds correctly)", ax=axes[1], cmap="viridis")
plt.tight_layout()
plt.savefig("swiss_roll.png", dpi=150, bbox_inches="tight")
```

---

## 11. UMAP (requires pip install dimkit[umap])

```python
from dimkit import UMAPReducer
from sklearn.preprocessing import StandardScaler
from dimkit.datasets import load_digits

X, y, _ = load_digits()
X_scaled = StandardScaler().fit_transform(X)

reducer = UMAPReducer(n_components=2, n_neighbors=15, min_dist=0.1, random_state=42)
X_2d = reducer.fit_transform(X_scaled)

# Out-of-sample transform supported:
X_new_2d = reducer.transform(X_scaled[:10])
```

---

## 12. Autoencoder (requires pip install dimkit[deep])

```python
from dimkit.reducers.autoencoder import AutoencoderReducer
import numpy as np

X = np.random.default_rng(0).random((500, 30)).astype("float32")

reducer = AutoencoderReducer(
    n_components=4,
    hidden_dims=[64, 32],
    epochs=100,
    learning_rate=1e-3,
    random_state=42,
)
X_reduced = reducer.fit_transform(X)
X_reconstructed = reducer.inverse_transform(X_reduced)

metrics = reducer.get_evaluation_metrics(X, X_reduced)
print(f"Reconstruction MSE: {metrics['reconstruction_mse']:.6f}")
```

---

## 13. Preprocessing helpers

```python
from dimkit.utils.preprocessing import (
    scale_features,
    check_for_missing,
    impute_missing,
)
import numpy as np

X = np.array([[1.0, np.nan], [2.0, 3.0], [4.0, 5.0]])

# Check for missing values before scaling
info = check_for_missing(X)
print(info)  # {'has_missing': True, 'n_missing': 1, ...}

# Impute missing values
X_clean = impute_missing(X, strategy="mean")

# Scale
X_scaled, scaler = scale_features(X_clean, method="standard")
```

---

## 14. Evaluation metrics directly

```python
from dimkit.metrics import trustworthiness, reconstruction_mse
from dimkit import PCAReducer
from dimkit.datasets import load_iris
from sklearn.preprocessing import StandardScaler

X, y, _ = load_iris()
X_sc = StandardScaler().fit_transform(X)

reducer = PCAReducer(n_components=2)
X_2d = reducer.fit_transform(X_sc)

trust = trustworthiness(X_sc, X_2d, n_neighbors=5)
mse = reconstruction_mse(X_sc, reducer.inverse_transform(X_2d))

print(f"Trustworthiness: {trust:.4f}")
print(f"Reconstruction MSE: {mse:.6f}")
```
