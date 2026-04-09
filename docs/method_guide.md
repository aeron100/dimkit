# Method Guide

Complete reference for every dimensionality reduction technique in dimkit.

---

## Linear Methods

### PCA — Principal Component Analysis

| Property | Value |
|---|---|
| Family | Linear |
| Deterministic | Yes |
| Supports `transform()` | Yes |
| Supports `inverse_transform()` | Yes |
| Explained variance | Yes |
| Scalability | High |

**What it does**  
PCA identifies the orthogonal directions (principal components) of maximum variance in the data and projects samples onto them. Each component is a linear combination of original features. Components are ordered by decreasing variance.

**When to use**
- First-pass exploratory data analysis on continuous numeric data
- Noise reduction before downstream modeling
- Preprocessing before clustering or classification
- When you need interpretable components (loadings map back to original features)
- Large datasets — PCA scales well

**When NOT to use**
- Data with complex nonlinear structure
- When local cluster geometry matters more than global variance

**Key parameters**
- `n_components` — how many PCs to retain
- `whiten=True` — normalise component variance; useful before k-means or ICA

**Cautions**
- Explained variance ratio measures captured *linear* variance — it does not measure cluster quality or semantic meaning
- PCA is variance-maximising, which means it is sensitive to outliers
- Two datasets can have identical EVR but very different cluster structure

---

### TruncatedSVD (Latent Semantic Analysis)

| Property | Value |
|---|---|
| Family | Linear |
| Deterministic | Yes |
| Supports `transform()` | Yes |
| Supports `inverse_transform()` | Yes |
| Explained variance | Yes |
| Scalability | High |

**What it does**  
Performs truncated singular value decomposition *without* mean-centering the data. This preserves matrix sparsity, making it suitable for TF-IDF matrices and other sparse representations. The technique is also known as Latent Semantic Analysis (LSA) in NLP contexts.

**When to use**
- Sparse matrices (TF-IDF, bag-of-words, one-hot encoded data)
- Very high-dimensional feature spaces
- When mean-centering is too expensive or would destroy sparsity

**When NOT to use**
- Dense numerical data — use PCA instead (it accounts for the mean)

**Cautions**
- Components differ from PCA because the data is not mean-centred
- Explained variance ratios tend to be inflated for sparse data

---

### FactorAnalysis

| Property | Value |
|---|---|
| Family | Linear |
| Deterministic | Yes |
| Supports `transform()` | Yes |
| Supports `inverse_transform()` | No |
| Explained variance | No |
| Scalability | Medium |

**What it does**  
Models observed features as linear combinations of hidden latent factors plus per-feature noise (heteroscedastic noise model). Unlike PCA, factors are not required to be orthogonal and each feature can have its own noise variance.

**When to use**
- Survey data, psychometrics, questionnaire analysis
- When you have a theoretical reason to believe latent factors generate the observed features
- When features have different noise levels

**Cautions**
- Factor Analysis and PCA answer different questions — FA assumes a generative model; PCA maximises variance
- Rotation (varimax, quartimax) can improve interpretability of factors

---

### FastICA — Independent Component Analysis

| Property | Value |
|---|---|
| Family | Linear |
| Deterministic | No (stochastic initialisation) |
| Supports `transform()` | Yes |
| Supports `inverse_transform()` | Yes |
| Explained variance | No |
| Scalability | Medium |

**What it does**  
Finds a linear transformation such that the resulting components are as statistically independent as possible (maximising non-Gaussianity). Primarily used for blind source separation.

**When to use**
- Separating mixed signals (EEG, fMRI, audio)
- When statistical independence is the desired property

**When NOT to use**
- General-purpose dimensionality reduction — PCA is usually better
- When the number of independent sources is unknown

**Cautions**
- Component ordering and sign are arbitrary
- Set `random_state` for reproducibility
- ICA does not provide an explained variance metric

---

## Nonlinear / Manifold Methods

### t-SNE — t-Distributed Stochastic Neighbour Embedding

| Property | Value |
|---|---|
| Family | Manifold |
| Deterministic | No (stochastic) |
| Supports `transform()` | **No** |
| Supports `inverse_transform()` | No |
| Explained variance | No |
| Scalability | Low |

**What it does**  
Models high-dimensional pairwise similarities as probabilities and finds a low-dimensional map that preserves those probabilities. Uses a Student-t distribution in the embedding space to avoid the crowding problem.

**When to use**
- 2D or 3D visualization of high-dimensional data
- Revealing local cluster structure
- Datasets up to ~10,000–50,000 samples

**When NOT to use**
- Large datasets (>50k samples) — very slow O(n² log n)
- When global distance structure matters
- When out-of-sample projection is needed (use UMAP instead)

**Cautions** ⚠️
- **Cluster sizes in t-SNE plots are NOT meaningful** — do not infer cluster size from visual area
- **Distances between clusters are NOT meaningful** — do not infer cluster relationships from visual spacing
- Always set `random_state` — output varies significantly between runs
- `perplexity` controls the effective neighbourhood size (typically 5–50); tune for your data
- Different perplexity values can reveal different structure — try several

---

### UMAP — Uniform Manifold Approximation and Projection

| Property | Value |
|---|---|
| Family | Manifold |
| Deterministic | No (stochastic) |
| Supports `transform()` | **Yes** |
| Supports `inverse_transform()` | No |
| Explained variance | No |
| Scalability | High |

**What it does**  
Constructs a fuzzy topological representation of the data using Riemannian geometry and algebraic topology, then optimises a low-dimensional layout to match it.

**When to use**
- Scalable manifold-style visualization (better than t-SNE for large datasets)
- When out-of-sample projection is needed
- When approximate global topology should be preserved

**Cautions**
- Set `random_state` — stochastic
- `n_neighbors` controls local/global balance: small = local detail, large = global structure
- Global distances are more meaningful than t-SNE but still approximate
- Requires `pip install dimkit[umap]`

---

### Isomap

| Property | Value |
|---|---|
| Family | Manifold |
| Deterministic | Yes |
| Supports `transform()` | Yes |
| Supports `inverse_transform()` | No |
| Explained variance | No |
| Scalability | Medium |

**What it does**  
Extends classical MDS by replacing Euclidean distances with geodesic distances computed along a k-nearest-neighbour graph. Preserves the intrinsic geometry of curved manifolds.

**When to use**
- Data lying on a smooth, well-sampled manifold (Swiss roll, face images, pose estimation)
- When geodesic rather than Euclidean distances are meaningful

**Cautions**
- `n_neighbors` is critical: too small = disconnected graph; too large = geodesic short-circuits
- Sensitive to noise — noisy geodesic paths distort the embedding
- Does not scale well to very large datasets

---

### LLE — Locally Linear Embedding

| Property | Value |
|---|---|
| Family | Manifold |
| Deterministic | Yes |
| Supports `transform()` | Yes |
| Supports `inverse_transform()` | No |
| Explained variance | No |
| Scalability | Medium |

**What it does**  
Reconstructs each point as a weighted linear combination of its k nearest neighbours and finds a low-dimensional embedding that preserves those reconstruction weights.

**Variants**
- `standard` — original LLE
- `hessian` — more accurate on curved manifolds; requires `n_neighbors > n_components * (n_components + 3) / 2`
- `modified` — handles degenerate neighbourhoods better
- `ltsa` — local tangent space alignment

**Cautions**
- Very sensitive to `n_neighbors`
- Fails on sparse or noisy data
- Hessian and LTSA variants require larger neighbourhoods

---

### MDS — Multidimensional Scaling

| Property | Value |
|---|---|
| Family | Manifold |
| Deterministic | No (stochastic SMACOF) |
| Supports `transform()` | **No** |
| Supports `inverse_transform()` | No |
| Explained variance | No |
| Scalability | Low |

**What it does**  
Finds a low-dimensional embedding that preserves pairwise distances as faithfully as possible, minimising a *stress* function.

**When to use**
- When you have a dissimilarity or distance matrix
- When explicit pairwise distance preservation is the goal

**Cautions**
- O(n²) memory — impractical for more than ~5,000 samples
- Stochastic — set `random_state`
- Does not support out-of-sample projection

---

### SpectralEmbedding

| Property | Value |
|---|---|
| Family | Manifold |
| Deterministic | No (stochastic eigensolver) |
| Supports `transform()` | **No** |
| Supports `inverse_transform()` | No |
| Explained variance | No |
| Scalability | Medium |

**What it does**  
Builds an affinity matrix (k-NN graph or RBF kernel), computes the normalised graph Laplacian, and uses its leading eigenvectors as the embedding. Closely related to spectral clustering.

**When to use**
- Graph-structured data
- Preprocessing step before spectral clustering

**Cautions**
- Does not support out-of-sample projection
- Choice of affinity method matters significantly

---

## Deep Learning Method

### Autoencoder

| Property | Value |
|---|---|
| Family | Deep |
| Deterministic | No (random weight init) |
| Supports `transform()` | Yes |
| Supports `inverse_transform()` | Yes |
| Explained variance | No |
| Scalability | High (with GPU) |

**What it does**  
Trains a symmetric encoder–decoder neural network where the bottleneck layer has `n_components` units. The encoder compresses data to the bottleneck; the decoder reconstructs from it.

**When to use**
- Large datasets with complex nonlinear structure
- When reconstruction quality is important
- When GPU acceleration is available

**Cautions**
- Requires `pip install dimkit[deep]`
- Sensitive to architecture (hidden_dims, epochs, learning_rate)
- Not interpretable
- Small datasets risk overfitting
- Stochastic — set `random_state`

---

## Choosing the Right Method

| Goal | Best choice | Alternatives |
|---|---|---|
| Quick EDA / baseline | PCA | TruncatedSVD |
| 2D/3D visualization | UMAP | t-SNE |
| Large dataset visualization | UMAP | PCA |
| Preprocessing before ML | PCA | TruncatedSVD |
| Sparse matrix | TruncatedSVD | PCA |
| Manifold geometry | Isomap | LLE, UMAP |
| Interpretable components | PCA | FactorAnalysis |
| Latent factor model | FactorAnalysis | PCA |
| Source separation | FastICA | — |
| Distance preservation | MDS | Isomap |
| Out-of-sample projection | PCA, UMAP, Isomap | LLE |
