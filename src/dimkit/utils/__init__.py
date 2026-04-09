"""Utility subpackage: validation, preprocessing, and metadata."""

from dimkit.utils.preprocessing import (
    check_for_missing,
    impute_missing,
    scale_features,
    standardize_features,
)
from dimkit.utils.validation import (
    check_optional_dependency,
    validate_array,
    validate_n_components,
)

__all__ = [
    "validate_array",
    "validate_n_components",
    "check_optional_dependency",
    "standardize_features",
    "scale_features",
    "check_for_missing",
    "impute_missing",
]
