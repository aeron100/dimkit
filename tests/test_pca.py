"""Tests for PCAReducer."""
import numpy as np
import pytest

from dimkit import PCAReducer
from dimkit.exceptions import NotFittedError, ValidationError


class TestPCAReducer:

    def test_fit_transform_output_shape(self, X_small):
        r = PCAReducer(n_components=2)
        X_r = r.fit_transform(X_small)
        assert X_r.shape == (X_small.shape[0], 2)

    def test_transform_after_fit(self, X_small):
        r = PCAReducer(n_components=2)
        r.fit(X_small)
        X_r = r.transform(X_small)
        assert X_r.shape == (X_small.shape[0], 2)

    def test_explained_variance_ratio_sums_leq_one(self, X_small):
        r = PCAReducer(n_components=5)
        r.fit(X_small)
        evr = r.explained_variance_ratio_
        assert evr is not None
        assert evr.sum() <= 1.0 + 1e-9
        assert len(evr) == 5

    def test_inverse_transform_shape(self, X_small):
        r = PCAReducer(n_components=3)
        X_r = r.fit_transform(X_small)
        X_rec = r.inverse_transform(X_r)
        assert X_rec.shape == X_small.shape

    def test_reconstruction_error_decreases_with_more_components(self, X_small):
        r2 = PCAReducer(n_components=2)
        r5 = PCAReducer(n_components=5)
        X_r2 = r2.fit_transform(X_small)
        X_r5 = r5.fit_transform(X_small)
        mse2 = np.mean((X_small - r2.inverse_transform(X_r2)) ** 2)
        mse5 = np.mean((X_small - r5.inverse_transform(X_r5)) ** 2)
        assert mse5 < mse2

    def test_deterministic(self, X_small):
        r1 = PCAReducer(n_components=2, random_state=0)
        r2 = PCAReducer(n_components=2, random_state=0)
        np.testing.assert_array_almost_equal(
            np.abs(r1.fit_transform(X_small)),
            np.abs(r2.fit_transform(X_small)),
        )

    def test_evaluation_metrics(self, X_small):
        r = PCAReducer(n_components=3)
        X_r = r.fit_transform(X_small)
        metrics = r.get_evaluation_metrics(X_small, X_r)
        assert "total_explained_variance" in metrics
        assert "reconstruction_mse" in metrics
        assert 0.0 < metrics["total_explained_variance"] <= 1.0

    def test_components_shape(self, X_small):
        r = PCAReducer(n_components=4)
        r.fit(X_small)
        assert r.components_.shape == (4, X_small.shape[1])

    def test_interpretation_is_string(self):
        r = PCAReducer()
        assert isinstance(r.get_interpretation(), str)
        assert len(r.get_interpretation()) > 10

    def test_invalid_n_components(self, X_small):
        r = PCAReducer(n_components=X_small.shape[1] + 1)
        with pytest.raises(ValidationError):
            r.fit(X_small)

    def test_nan_input_raises(self, X_small):
        X_bad = X_small.copy()
        X_bad[0, 0] = np.nan
        r = PCAReducer(n_components=2)
        with pytest.raises(ValidationError, match="NaN"):
            r.fit(X_bad)

    def test_1d_input_raises(self):
        r = PCAReducer(n_components=2)
        with pytest.raises(ValidationError):
            r.fit(np.array([1.0, 2.0, 3.0]))

    def test_get_params_whiten(self):
        r = PCAReducer(n_components=2, whiten=True)
        assert r.get_params()["whiten"] is True
