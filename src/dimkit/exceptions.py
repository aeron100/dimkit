"""
Custom exceptions for dimkit.

All exceptions are subclasses of ``DimkitError`` so callers can catch the
entire family with a single ``except DimkitError``.
"""
from __future__ import annotations


class DimkitError(Exception):
    """Root exception for all dimkit errors."""


class NotFittedError(DimkitError):
    """Raised when ``transform`` or an attribute is accessed before ``fit``."""

    def __init__(self, reducer_name: str) -> None:
        super().__init__(
            f"'{reducer_name}' has not been fitted. "
            "Call fit() or fit_transform() before accessing results."
        )


class TransformNotSupportedError(DimkitError):
    """Raised when a reducer does not support out-of-sample transform."""

    def __init__(self, reducer_name: str, hint: str = "") -> None:
        msg = (
            f"'{reducer_name}' does not support transform() on new data. "
            "Use fit_transform() on the full dataset instead."
        )
        if hint:
            msg += f" {hint}"
        super().__init__(msg)


class MissingDependencyError(DimkitError):
    """Raised when an optional dependency is required but not installed."""

    def __init__(self, package: str, extra: str) -> None:
        super().__init__(
            f"'{package}' is required but not installed. "
            f"Install it with: pip install dimkit[{extra}]"
        )


class ValidationError(DimkitError):
    """Raised when input data fails validation checks."""
