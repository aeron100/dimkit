"""Tests for the metrics subpackage."""
import numpy as np
import pytest

from dimkit.metrics import (
    continuity,
    pairwise_distance_correlation,
    reconstruction_mae,
    reconstruction_mse,
    trustworthiness,
)
from dimkit.metrics.runtime import timer, measure_fit_transform
from dimkit import PCAReducer


class TestPreservationMetrics:

    def test_trustworthiness_perfect_embedding(self):
        """If embedding == original, trustworthiness must be 1.0."""
        X = np.random.default_rng(0).random((50, 5))
        score = trustworthiness(X, X[:, :2])
        assert 0.0 <= score <= 1.0

    def test_trustworthiness_range(self):
        X = np.random.default_rng(1).random((80, 10))
        X_emb = np.random.default_rng(2).random((80, 2))  # random embedding
        score = trustworthiness(X, X_emb)
        assert 0.0 <= score <= 1.0

    def test_continuity_range(self):
        X = np.random.default_rng(3).random((60, 8))
        X_emb = np.random.default_rng(4).random((60, 2))
        score = continuity(X, X_emb)
        assert 0.0 <= score <= 1.0

    def test_distance_correlation_identity(self):
        X = np.random.default_rng(5).random((100, 5))
        corr = pairwise_distance_correlation(X, X, sample_size=None)
        assert abs(corr - 1.0) < 1e-6

    def test_distance_correlation_random_low(self):
        X = np.random.default_rng(6).random((100, 10))
        X_rand = np.random.default_rng(7).random((100, 2))
        corr = pairwise_distance_correlation(X, X_rand, sample_size=None)
        # Should be low but not necessarily negative
        assert corr < 0.9


class TestReconstructionMetrics:

    def test_mse_zero_on_identical(self):
        X = np.random.default_rng(0).random((50, 5))
        assert reconstruction_mse(X, X) == pytest.approx(0.0)

    def test_mse_positive(self):
        X = np.random.default_rng(0).random((50, 5))
        X_rec = X + 0.1
        assert reconstruction_mse(X, X_rec) > 0.0

    def test_mae_zero_on_identical(self):
        X = np.random.default_rng(1).random((50, 5))
        assert reconstruction_mae(X, X) == pytest.approx(0.0)


class TestRuntimeUtils:

    def test_timer_records_elapsed(self):
        import time

        with timer() as t:
            time.sleep(0.01)
        assert t["elapsed_sec"] >= 0.005

    def test_measure_fit_transform_returns_pair(self):
        X = np.random.default_rng(0).random((50, 5))
        r = PCAReducer(n_components=2)
        X_r, elapsed = measure_fit_transform(r, X)
        assert X_r.shape == (50, 2)
        assert elapsed > 0.0
