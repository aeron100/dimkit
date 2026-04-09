"""
Shared pytest fixtures for dimkit tests.
"""
import numpy as np
import pytest


@pytest.fixture(scope="session")
def rng() -> np.random.Generator:
    return np.random.default_rng(42)


@pytest.fixture(scope="session")
def X_small(rng) -> np.ndarray:
    """Small dense dataset: 80 samples, 10 features."""
    return rng.standard_normal((80, 10))


@pytest.fixture(scope="session")
def X_medium(rng) -> np.ndarray:
    """Medium dense dataset: 200 samples, 20 features."""
    return rng.standard_normal((200, 20))


@pytest.fixture(scope="session")
def y_small(rng) -> np.ndarray:
    """Integer class labels for X_small."""
    return rng.integers(0, 3, size=80)


@pytest.fixture(scope="session")
def iris_data():
    from dimkit.datasets import load_iris
    return load_iris()
