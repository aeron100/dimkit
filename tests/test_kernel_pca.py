"""Tests for KernelPCAReducer."""
import numpy as np
import pytest

from dimkit import KernelPCAReducer
from dimkit.exceptions import NotFittedError, ValidationError


class TestKernelPCAReducer:

    def test_fit_transform_shape(self, X_small):
        r = KernelPCAReducer(n_components=2, kernel="rbf")
        X_r = r.fit_transform(X_small)
        assert X_r.shape == (X_small.shape[0], 2)

    def test_transform_after_fit(self, X_small):
        r = KernelPCAReducer(n_components=2, kernel="rbf")
        r.fit(X_small)
        X_r = r.transform(X_small)
        assert X_r.shape == (X_small.shape[0], 2)

    def test_not_fitted_error(self, X_small):
        r = KernelPCAReducer(n_components=2)
        with pytest.raises(NotFittedError):
            r.transform(X_small)

    @pytest.mark.parametrize("kernel", ["linear", "rbf", "cosine", "poly"])
    def test_multiple_kernels(self, X_small, kernel):
        r = KernelPCAReducer(n_components=2, kernel=kernel)
        X_r = r.fit_transform(X_small)
        assert X_r.shape == (X_small.shape[0], 2)

    def test_inverse_transform_requires_flag(self, X_small):
        r = KernelPCAReducer(n_components=2, fit_inverse_transform=False)
        X_r = r.fit_transform(X_small)
        with pytest.raises(RuntimeError, match="fit_inverse_transform=True"):
            r.inverse_transform(X_r)

    def test_inverse_transform_with_flag(self, X_small):
        r = KernelPCAReducer(n_components=3, kernel="rbf", fit_inverse_transform=True)
        X_r = r.fit_transform(X_small)
        X_rec = r.inverse_transform(X_r)
        assert X_rec.shape == X_small.shape

    def test_eigenvalues_after_fit(self, X_small):
        r = KernelPCAReducer(n_components=2, kernel="rbf")
        r.fit(X_small)
        assert r.lambdas_ is not None
        assert len(r.lambdas_) == 2

    def test_get_params_includes_kernel(self):
        r = KernelPCAReducer(n_components=2, kernel="poly", degree=4)
        p = r.get_params()
        assert p["kernel"] == "poly"
        assert p["degree"] == 4

    def test_linearity_flag(self):
        assert KernelPCAReducer.linearity == "nonlinear"

    def test_interpretation_is_string(self):
        r = KernelPCAReducer()
        assert isinstance(r.get_interpretation(), str)
        assert "kernel" in r.get_interpretation().lower()

    def test_nan_input_raises(self, X_small):
        X_bad = X_small.copy()
        X_bad[0, 0] = np.nan
        r = KernelPCAReducer(n_components=2)
        with pytest.raises(ValidationError):
            r.fit(X_bad)
