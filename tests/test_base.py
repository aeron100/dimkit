"""Tests for the BaseReducer contract."""
import numpy as np
import pytest

from dimkit import PCAReducer
from dimkit.exceptions import NotFittedError, ValidationError


class TestBaseReducerContract:
    """Verify that the base-class API contract is honoured by PCA as a proxy."""

    def test_repr(self):
        r = PCAReducer(n_components=3)
        assert "PCAReducer" in repr(r)
        assert "n_components=3" in repr(r)

    def test_get_params_returns_dict(self):
        r = PCAReducer(n_components=2, random_state=7)
        p = r.get_params()
        assert p["n_components"] == 2
        assert p["random_state"] == 7

    def test_set_params_updates(self):
        r = PCAReducer(n_components=2)
        r.set_params(n_components=4)
        assert r.n_components == 4

    def test_set_params_invalid_key_raises(self):
        r = PCAReducer()
        with pytest.raises(ValueError, match="not a valid parameter"):
            r.set_params(nonexistent_param=99)

    def test_not_fitted_error_before_transform(self, X_small):
        r = PCAReducer(n_components=2)
        with pytest.raises(NotFittedError):
            r.transform(X_small)

    def test_summary_structure(self, X_small):
        r = PCAReducer(n_components=2)
        r.fit(X_small)
        s = r.summary()
        assert isinstance(s, dict)
        assert s["method_name"] == "PCA"
        assert s["is_fitted"] is True
        assert s["fit_time_sec"] is not None

    def test_class_metadata_flags(self):
        r = PCAReducer()
        assert r.method_name == "PCA"
        assert r.linearity == "linear"
        assert r.deterministic is True
        assert r.supports_transform is True
        assert r.supports_explained_variance is True
        assert r.supports_inverse_transform is True

    def test_fit_returns_self(self, X_small):
        r = PCAReducer(n_components=2)
        result = r.fit(X_small)
        assert result is r

    def test_fit_transform_shape(self, X_small):
        r = PCAReducer(n_components=3)
        X_r = r.fit_transform(X_small)
        assert X_r.shape == (X_small.shape[0], 3)
