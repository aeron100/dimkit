"""Tests for TSNEReducer — including unsupported transform behaviour."""
import numpy as np
import pytest

from dimkit import TSNEReducer
from dimkit.exceptions import TransformNotSupportedError


class TestTSNEReducer:

    def test_fit_transform_shape(self, X_small):
        r = TSNEReducer(n_components=2, max_iter=250, perplexity=10)
        X_r = r.fit_transform(X_small)
        assert X_r.shape == (X_small.shape[0], 2)

    def test_transform_raises(self, X_small):
        """transform() must raise TransformNotSupportedError, not silently fail."""
        r = TSNEReducer(n_components=2, max_iter=250, perplexity=10)
        r.fit(X_small)
        with pytest.raises(TransformNotSupportedError):
            r.transform(X_small)

    def test_supports_transform_flag(self):
        assert TSNEReducer.supports_transform is False

    def test_kl_divergence_available_after_fit(self, X_small):
        r = TSNEReducer(n_components=2, max_iter=250, perplexity=10)
        r.fit_transform(X_small)
        assert r.kl_divergence_ is not None
        assert r.kl_divergence_ > 0

    def test_perplexity_too_large_raises(self, X_small):
        """Perplexity >= n_samples must raise ValueError."""
        r = TSNEReducer(n_components=2, perplexity=X_small.shape[0] + 1)
        with pytest.raises(ValueError, match="perplexity"):
            r.fit_transform(X_small)

    def test_get_params_includes_perplexity(self):
        r = TSNEReducer(perplexity=20.0)
        assert r.get_params()["perplexity"] == 20.0

    def test_linearity_flag(self):
        assert TSNEReducer.linearity == "nonlinear"

    def test_deterministic_flag(self):
        assert TSNEReducer.deterministic is False

    def test_fit_sets_fitted_flag(self, X_small):
        r = TSNEReducer(n_components=2, max_iter=250, perplexity=10)
        assert not r._is_fitted
        r.fit(X_small)
        assert r._is_fitted
