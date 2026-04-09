"""Tests for the ParameterSweep and sweep_param utilities."""
import numpy as np
import pytest

from dimkit import PCAReducer, IsomapReducer
from dimkit.tuning import ParameterSweep, SweepResult, sweep_param


class TestParameterSweep:

    def test_returns_sweep_result(self, X_small):
        sweep = ParameterSweep(
            PCAReducer,
            param_name="n_components",
            param_values=[2, 3],
            verbose=False,
        )
        result = sweep.fit(X_small)
        assert isinstance(result, SweepResult)

    def test_one_point_per_value(self, X_small):
        values = [2, 3, 4]
        sweep = ParameterSweep(
            PCAReducer,
            param_name="n_components",
            param_values=values,
            verbose=False,
        )
        result = sweep.fit(X_small)
        assert len(result.points) == len(values)

    def test_param_values_recorded(self, X_small):
        values = [2, 4]
        sweep = ParameterSweep(
            PCAReducer,
            param_name="n_components",
            param_values=values,
            verbose=False,
        )
        result = sweep.fit(X_small)
        recorded = [p.param_value for p in result.points]
        assert recorded == values

    def test_embedding_shapes(self, X_small):
        sweep = ParameterSweep(
            PCAReducer,
            param_name="n_components",
            param_values=[2, 3],
            verbose=False,
        )
        result = sweep.fit(X_small)
        for point, n in zip(result.points, [2, 3]):
            assert point.embedding.shape == (X_small.shape[0], n)

    def test_trustworthiness_in_range(self, X_small):
        sweep = ParameterSweep(
            PCAReducer,
            param_name="n_components",
            param_values=[2],
            verbose=False,
        )
        result = sweep.fit(X_small)
        t = result.points[0].trustworthiness
        assert t is not None
        assert 0.0 <= t <= 1.0

    def test_runtime_positive(self, X_small):
        sweep = ParameterSweep(
            PCAReducer,
            param_name="n_components",
            param_values=[2],
            verbose=False,
        )
        result = sweep.fit(X_small)
        assert result.points[0].runtime_sec > 0.0

    def test_best_trustworthiness(self, X_small):
        sweep = ParameterSweep(
            PCAReducer,
            param_name="n_components",
            param_values=[2, 4, 6],
            verbose=False,
        )
        result = sweep.fit(X_small)
        best = result.best("trustworthiness")
        assert best is not None

    def test_summary_returns_dataframe(self, X_small):
        pd = pytest.importorskip("pandas")
        sweep = ParameterSweep(
            PCAReducer,
            param_name="n_components",
            param_values=[2, 3],
            verbose=False,
        )
        result = sweep.fit(X_small)
        df = result.summary()
        assert df.shape[0] == 2
        assert "param_value" in df.columns

    def test_fixed_params_passed(self, X_small):
        sweep = ParameterSweep(
            PCAReducer,
            param_name="n_components",
            param_values=[2],
            fixed_params={"random_state": 99},
            verbose=False,
        )
        result = sweep.fit(X_small)
        assert result.points[0].error is None

    def test_sweep_param_convenience(self, X_small):
        result = sweep_param(
            PCAReducer,
            X_small,
            param_name="n_components",
            param_values=[2, 3],
            verbose=False,
        )
        assert isinstance(result, SweepResult)
        assert len(result.points) == 2

    def test_invalid_param_recorded_as_error(self, X_small):
        """A param value that causes the reducer to fail is recorded, not raised."""
        sweep = ParameterSweep(
            IsomapReducer,
            param_name="n_neighbors",
            # n_neighbors=0 is invalid
            param_values=[0, 5],
            verbose=False,
        )
        result = sweep.fit(X_small)
        failed = [p for p in result.points if p.error is not None]
        assert len(failed) >= 1
        assert len(result.points) == 2  # sweep continues past failures

    def test_plot_returns_axes(self, X_small):
        import matplotlib
        matplotlib.use("Agg")
        sweep = ParameterSweep(
            PCAReducer,
            param_name="n_components",
            param_values=[2, 3, 4],
            verbose=False,
        )
        result = sweep.fit(X_small)
        ax = result.plot(metric="trustworthiness")
        assert ax is not None
