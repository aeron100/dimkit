"""Tests for compare_reducers and ComparisonReport."""
import numpy as np
import pytest

from dimkit import PCAReducer, TSNEReducer, TruncatedSVDReducer
from dimkit.compare import ComparisonReport, ReducerResult, compare_reducers


class TestCompareReducers:

    def test_returns_comparison_report(self, X_small):
        report = compare_reducers(
            X_small,
            [PCAReducer(n_components=2)],
            compute_trustworthiness=False,
            verbose=False,
        )
        assert isinstance(report, ComparisonReport)

    def test_one_result_per_reducer(self, X_small):
        reducers = [PCAReducer(n_components=2), TruncatedSVDReducer(n_components=2)]
        report = compare_reducers(
            X_small, reducers, compute_trustworthiness=False, verbose=False
        )
        assert len(report.results) == 2

    def test_result_embedding_shape(self, X_small):
        report = compare_reducers(
            X_small,
            [PCAReducer(n_components=2)],
            compute_trustworthiness=False,
            verbose=False,
        )
        r = report.results[0]
        assert r.embedding.shape == (X_small.shape[0], 2)

    def test_string_shorthand_pca(self, X_small):
        report = compare_reducers(
            X_small, ["pca"], n_components=2,
            compute_trustworthiness=False, verbose=False
        )
        assert report.results[0].reducer_name == "PCA"

    def test_string_shorthand_invalid(self, X_small):
        with pytest.raises(ValueError, match="Unknown reducer shorthand"):
            compare_reducers(X_small, ["invalid_method"], verbose=False)

    def test_trustworthiness_computed(self, X_small):
        report = compare_reducers(
            X_small,
            [PCAReducer(n_components=2)],
            compute_trustworthiness=True,
            verbose=False,
        )
        r = report.results[0]
        assert r.trustworthiness_score is not None
        assert 0.0 <= r.trustworthiness_score <= 1.0

    def test_runtime_positive(self, X_small):
        report = compare_reducers(
            X_small,
            [PCAReducer(n_components=2)],
            compute_trustworthiness=False,
            verbose=False,
        )
        assert report.results[0].runtime_sec > 0.0

    def test_successful_filters_errors(self, X_small):
        report = compare_reducers(
            X_small,
            [PCAReducer(n_components=2)],
            compute_trustworthiness=False,
            verbose=False,
        )
        assert len(report.successful()) == 1

    def test_fastest_returns_result(self, X_small):
        report = compare_reducers(
            X_small,
            [PCAReducer(n_components=2), TruncatedSVDReducer(n_components=2)],
            compute_trustworthiness=False,
            verbose=False,
        )
        fastest = report.fastest()
        assert fastest is not None
        assert isinstance(fastest.reducer_name, str)

    def test_to_dict_structure(self, X_small):
        report = compare_reducers(
            X_small,
            [PCAReducer(n_components=2)],
            compute_trustworthiness=False,
            verbose=False,
        )
        d = report.results[0].to_dict()
        assert "reducer" in d
        assert "runtime_sec" in d
        assert "n_components" in d

    def test_tsne_notes_warn_no_transform(self, X_small):
        report = compare_reducers(
            X_small,
            [TSNEReducer(n_components=2, max_iter=250, perplexity=10)],
            compute_trustworthiness=False,
            verbose=False,
        )
        r = report.results[0]
        assert any("transform()" in n for n in r.notes)


class TestRecommender:
    def test_recommend_pca_interpretability(self):
        from dimkit.compare import recommend_reducer

        rec = recommend_reducer(
            goal="preprocessing", interpretability_needed=True
        )
        assert rec.primary in {"PCA", "FactorAnalysis"}

    def test_recommend_sparse(self):
        from dimkit.compare import recommend_reducer

        rec = recommend_reducer(goal="visualization", sparse=True)
        assert rec.primary == "TruncatedSVD"

    def test_recommendation_has_reasoning(self):
        from dimkit.compare import recommend_reducer

        rec = recommend_reducer()
        assert len(rec.reasoning) > 10

    def test_str_output(self):
        from dimkit.compare import recommend_reducer

        rec = recommend_reducer(goal="visualization", data_shape=(200, 20))
        output = str(rec)
        assert "Recommendation:" in output
