"""Tests for input validation utilities."""
import numpy as np
import pytest

from dimkit.exceptions import ValidationError
from dimkit.utils.validation import (
    check_optional_dependency,
    validate_array,
    validate_n_components,
)


class TestValidateArray:

    def test_accepts_ndarray(self):
        X = np.ones((10, 5))
        out = validate_array(X)
        assert out.dtype == np.float64

    def test_accepts_list_of_lists(self):
        X = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
        out = validate_array(X)
        assert out.shape == (3, 2)

    def test_accepts_dataframe(self):
        pd_mod = pytest.importorskip("pandas")
        df = pd_mod.DataFrame({"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0]})
        out = validate_array(df)
        assert out.shape == (3, 2)

    def test_rejects_1d(self):
        with pytest.raises(ValidationError, match="2-D"):
            validate_array(np.array([1.0, 2.0, 3.0]))

    def test_rejects_nan(self):
        X = np.array([[1.0, np.nan], [2.0, 3.0]])
        with pytest.raises(ValidationError, match="NaN"):
            validate_array(X)

    def test_rejects_inf(self):
        X = np.array([[1.0, np.inf], [2.0, 3.0]])
        with pytest.raises(ValidationError, match="infinite"):
            validate_array(X)

    def test_rejects_too_few_samples(self):
        with pytest.raises(ValidationError, match="2 samples"):
            validate_array(np.array([[1.0, 2.0]]))

    def test_converts_to_float64(self):
        X = np.array([[1, 2], [3, 4], [5, 6]], dtype=np.int32)
        out = validate_array(X)
        assert out.dtype == np.float64


class TestValidateNComponents:

    def test_valid(self):
        validate_n_components(2, 10, 50)  # no error

    def test_too_large_vs_features(self):
        with pytest.raises(ValidationError, match="n_features"):
            validate_n_components(11, 10, 50)

    def test_too_large_vs_samples(self):
        with pytest.raises(ValidationError, match="n_samples"):
            validate_n_components(50, 10, 50)

    def test_zero_raises(self):
        with pytest.raises(ValidationError):
            validate_n_components(0, 10, 50)

    def test_negative_raises(self):
        with pytest.raises(ValidationError):
            validate_n_components(-1, 10, 50)


class TestCheckOptionalDependency:

    def test_present_package_does_not_raise(self):
        check_optional_dependency("numpy", "some_extra")  # numpy is always present

    def test_missing_package_raises(self):
        from dimkit.exceptions import MissingDependencyError

        with pytest.raises(MissingDependencyError, match="definitely_not_installed"):
            check_optional_dependency("definitely_not_installed", "some_extra")
