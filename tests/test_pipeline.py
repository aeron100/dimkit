"""
Tests for sklearn Pipeline compatibility.

dimkit reducers work as drop-in sklearn Pipeline steps because they implement
the full sklearn transformer contract: fit(X, y), transform(X),
fit_transform(X, y), get_params(deep), set_params(**params).
"""
import numpy as np
import pytest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from dimkit import (
    FactorAnalysisReducer,
    IsomapReducer,
    KernelPCAReducer,
    LLEReducer,
    NMFReducer,
    PCAReducer,
    TruncatedSVDReducer,
)


class TestSklearnPipelineCompatibility:

    def test_pca_in_pipeline(self, X_small):
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("reducer", PCAReducer(n_components=2)),
        ])
        X_r = pipe.fit_transform(X_small)
        assert X_r.shape == (X_small.shape[0], 2)

    def test_pipeline_fit_then_transform(self, X_small):
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("reducer", PCAReducer(n_components=3)),
        ])
        pipe.fit(X_small)
        X_r = pipe.transform(X_small)
        assert X_r.shape == (X_small.shape[0], 3)

    def test_kernel_pca_in_pipeline(self, X_small):
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("reducer", KernelPCAReducer(n_components=2, kernel="rbf")),
        ])
        X_r = pipe.fit_transform(X_small)
        assert X_r.shape == (X_small.shape[0], 2)

    def test_isomap_in_pipeline(self, X_small):
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("reducer", IsomapReducer(n_components=2, n_neighbors=5)),
        ])
        X_r = pipe.fit_transform(X_small)
        assert X_r.shape == (X_small.shape[0], 2)

    def test_lle_in_pipeline(self, X_small):
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("reducer", LLEReducer(n_components=2, n_neighbors=8)),
        ])
        X_r = pipe.fit_transform(X_small)
        assert X_r.shape == (X_small.shape[0], 2)

    def test_svd_in_pipeline(self, X_small):
        pipe = Pipeline([
            ("reducer", TruncatedSVDReducer(n_components=3)),
        ])
        X_r = pipe.fit_transform(X_small)
        assert X_r.shape == (X_small.shape[0], 3)

    def test_factor_analysis_in_pipeline(self, X_small):
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("reducer", FactorAnalysisReducer(n_components=2)),
        ])
        X_r = pipe.fit_transform(X_small)
        assert X_r.shape == (X_small.shape[0], 2)

    def test_nmf_in_pipeline(self, rng):
        X_nonneg = np.abs(rng.standard_normal((80, 10)))
        pipe = Pipeline([
            ("reducer", NMFReducer(n_components=3)),
        ])
        X_r = pipe.fit_transform(X_nonneg)
        assert X_r.shape == (80, 3)

    def test_get_params_via_pipeline(self, X_small):
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("reducer", PCAReducer(n_components=2)),
        ])
        params = pipe.get_params()
        assert "reducer__n_components" in params
        assert params["reducer__n_components"] == 2

    def test_set_params_via_pipeline(self, X_small):
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("reducer", PCAReducer(n_components=2)),
        ])
        pipe.set_params(reducer__n_components=4)
        X_r = pipe.fit_transform(X_small)
        assert X_r.shape == (X_small.shape[0], 4)

    def test_pipeline_train_test_split(self, X_small):
        """Verify that fit on train and transform on test works."""
        X_train, X_test = X_small[:60], X_small[60:]
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("reducer", PCAReducer(n_components=2)),
        ])
        pipe.fit(X_train)
        X_test_r = pipe.transform(X_test)
        assert X_test_r.shape == (len(X_test), 2)
