"""Tests for visualization utilities."""
import numpy as np
import pytest


@pytest.fixture(autouse=True)
def _no_display(monkeypatch):
    """Use non-interactive matplotlib backend for all tests in this module."""
    import matplotlib
    matplotlib.use("Agg")


class TestPlotEmbedding:

    def test_returns_axes(self):
        from dimkit.visualization import plot_embedding

        X = np.random.default_rng(0).random((50, 2))
        ax = plot_embedding(X, title="Test")
        assert ax is not None

    def test_with_labels(self):
        from dimkit.visualization import plot_embedding

        X = np.random.default_rng(1).random((60, 2))
        labels = np.array([0, 1, 2] * 20)
        ax = plot_embedding(X, labels=labels)
        assert ax is not None

    def test_raises_on_1d(self):
        from dimkit.visualization import plot_embedding

        with pytest.raises(ValueError):
            plot_embedding(np.array([1.0, 2.0, 3.0]))

    def test_save_path(self, tmp_path):
        from dimkit.visualization import plot_embedding

        X = np.random.default_rng(2).random((30, 2))
        out = tmp_path / "embedding.png"
        plot_embedding(X, save_path=str(out))
        assert out.exists()


class TestPlotScree:

    def test_scree_plot_runs(self):
        from dimkit import PCAReducer
        from dimkit.visualization import plot_scree

        X = np.random.default_rng(0).random((80, 10))
        r = PCAReducer(n_components=5)
        r.fit(X)
        ax = plot_scree(r)
        assert ax is not None

    def test_scree_raises_without_evr(self):
        from dimkit import TSNEReducer
        from dimkit.visualization import plot_scree

        r = TSNEReducer(n_components=2)
        with pytest.raises(AttributeError):
            plot_scree(r)


class TestPlotCumulativeVariance:

    def test_returns_axes(self):
        from dimkit import PCAReducer
        from dimkit.visualization import plot_cumulative_variance

        X = np.random.default_rng(0).random((80, 10))
        r = PCAReducer(n_components=5)
        r.fit(X)
        ax = plot_cumulative_variance(r)
        assert ax is not None


class TestPlotComparison:

    def test_comparison_plot(self):
        from dimkit import PCAReducer, TruncatedSVDReducer
        from dimkit.compare import compare_reducers
        from dimkit.visualization import plot_comparison

        X = np.random.default_rng(0).random((80, 10))
        report = compare_reducers(
            X,
            [PCAReducer(n_components=2), TruncatedSVDReducer(n_components=2)],
            compute_trustworthiness=False,
            verbose=False,
        )
        fig = plot_comparison(report.results)
        assert fig is not None
