"""Tests for TruncatedSVDReducer."""
import numpy as np
import pytest

from dimkit import TruncatedSVDReducer


class TestTruncatedSVDReducer:

    def test_fit_transform_shape(self, X_small):
        r = TruncatedSVDReducer(n_components=3)
        X_r = r.fit_transform(X_small)
        assert X_r.shape == (X_small.shape[0], 3)

    def test_transform_after_fit(self, X_small):
        r = TruncatedSVDReducer(n_components=2)
        r.fit(X_small)
        X_r = r.transform(X_small)
        assert X_r.shape == (X_small.shape[0], 2)

    def test_explained_variance_ratio(self, X_small):
        r = TruncatedSVDReducer(n_components=4)
        r.fit_transform(X_small)
        evr = r.explained_variance_ratio_
        assert evr is not None
        assert len(evr) == 4

    def test_inverse_transform(self, X_small):
        r = TruncatedSVDReducer(n_components=5)
        X_r = r.fit_transform(X_small)
        X_rec = r.inverse_transform(X_r)
        assert X_rec.shape == X_small.shape

    def test_components_shape(self, X_small):
        r = TruncatedSVDReducer(n_components=3)
        r.fit(X_small)
        assert r.components_.shape == (3, X_small.shape[1])

    def test_evaluation_metrics_keys(self, X_small):
        r = TruncatedSVDReducer(n_components=3)
        X_r = r.fit_transform(X_small)
        m = r.get_evaluation_metrics(X_small, X_r)
        assert "total_explained_variance" in m
        assert "reconstruction_mse" in m

    def test_get_params_includes_n_iter(self):
        r = TruncatedSVDReducer(n_components=2, n_iter=10)
        assert r.get_params()["n_iter"] == 10
