"""Tests for NMFReducer."""
import numpy as np
import pytest

from dimkit import NMFReducer
from dimkit.exceptions import ValidationError


@pytest.fixture
def X_nonneg(rng):
    """Non-negative data suitable for NMF."""
    return np.abs(rng.standard_normal((80, 10)))


class TestNMFReducer:

    def test_fit_transform_shape(self, X_nonneg):
        r = NMFReducer(n_components=3)
        X_r = r.fit_transform(X_nonneg)
        assert X_r.shape == (X_nonneg.shape[0], 3)

    def test_transform_after_fit(self, X_nonneg):
        r = NMFReducer(n_components=2)
        r.fit(X_nonneg)
        X_r = r.transform(X_nonneg)
        assert X_r.shape == (X_nonneg.shape[0], 2)

    def test_negative_input_raises(self, X_small):
        """Centred data contains negatives — NMF must reject it."""
        r = NMFReducer(n_components=2)
        with pytest.raises(ValidationError, match="non-negative"):
            r.fit_transform(X_small)  # X_small is standard normal, has negatives

    def test_components_shape(self, X_nonneg):
        r = NMFReducer(n_components=4)
        r.fit_transform(X_nonneg)
        assert r.components_.shape == (4, X_nonneg.shape[1])

    def test_reconstruction_err_positive(self, X_nonneg):
        r = NMFReducer(n_components=2)
        r.fit_transform(X_nonneg)
        assert r.reconstruction_err_ > 0.0

    def test_inverse_transform_shape(self, X_nonneg):
        r = NMFReducer(n_components=3)
        X_r = r.fit_transform(X_nonneg)
        X_rec = r.inverse_transform(X_r)
        assert X_rec.shape == X_nonneg.shape

    def test_evaluation_metrics(self, X_nonneg):
        r = NMFReducer(n_components=3)
        X_r = r.fit_transform(X_nonneg)
        m = r.get_evaluation_metrics(X_nonneg, X_r)
        assert "reconstruction_mse" in m
        assert "reconstruction_err_frobenius" in m
        assert m["reconstruction_mse"] >= 0.0

    def test_reconstruction_improves_with_more_components(self, X_nonneg):
        r2 = NMFReducer(n_components=2)
        r6 = NMFReducer(n_components=6)
        X_r2 = r2.fit_transform(X_nonneg)
        X_r6 = r6.fit_transform(X_nonneg)
        mse2 = r2.get_evaluation_metrics(X_nonneg, X_r2)["reconstruction_mse"]
        mse6 = r6.get_evaluation_metrics(X_nonneg, X_r6)["reconstruction_mse"]
        assert mse6 <= mse2

    def test_get_params(self):
        r = NMFReducer(n_components=3, max_iter=500, solver="mu")
        p = r.get_params()
        assert p["max_iter"] == 500
        assert p["solver"] == "mu"

    def test_interpretation_mentions_nonneg(self):
        assert "non-negative" in NMFReducer().get_interpretation().lower()
