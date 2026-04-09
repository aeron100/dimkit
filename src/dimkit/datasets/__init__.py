"""Sample datasets subpackage."""

from dimkit.datasets.loaders import load_csv, load_dataframe
from dimkit.datasets.sample_data import (
    load_digits,
    load_iris,
    make_blobs,
    make_swiss_roll,
)

__all__ = [
    "load_iris",
    "load_digits",
    "make_blobs",
    "make_swiss_roll",
    "load_csv",
    "load_dataframe",
]
