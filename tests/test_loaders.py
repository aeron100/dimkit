"""Tests for the CSV and DataFrame loaders."""
import numpy as np
import pytest


@pytest.fixture
def iris_csv(tmp_path):
    """Write the Iris dataset to a temporary CSV file."""
    from dimkit.datasets import load_iris
    import pandas as pd

    X, y, feature_names = load_iris()
    df = pd.DataFrame(X, columns=feature_names)
    df["species"] = y
    path = tmp_path / "iris.csv"
    df.to_csv(path, index=False)
    return path


@pytest.fixture
def iris_csv_with_id(tmp_path):
    """Iris CSV with an extra ID column."""
    from dimkit.datasets import load_iris
    import pandas as pd

    X, y, feature_names = load_iris()
    df = pd.DataFrame(X, columns=feature_names)
    df["species"] = y
    df.insert(0, "id", range(len(df)))
    path = tmp_path / "iris_with_id.csv"
    df.to_csv(path, index=False)
    return path


@pytest.fixture
def csv_with_nan(tmp_path):
    """CSV where a feature has some NaN values."""
    import pandas as pd

    df = pd.DataFrame(
        {"a": [1.0, np.nan, 3.0, 4.0, 5.0], "b": [2.0, 3.0, 4.0, 5.0, 6.0]}
    )
    path = tmp_path / "with_nan.csv"
    df.to_csv(path, index=False)
    return path


class TestLoadCSV:

    def test_basic_load(self, iris_csv):
        from dimkit.datasets import load_csv

        X, y, features = load_csv(iris_csv, target_col="species")
        assert X.shape == (150, 4)
        assert y is not None
        assert len(y) == 150
        assert len(features) == 4

    def test_no_target(self, iris_csv):
        from dimkit.datasets import load_csv

        X, y, features = load_csv(iris_csv)
        assert y is None
        assert X.shape[1] == 5  # includes species column as a feature

    def test_exclude_col(self, iris_csv_with_id):
        from dimkit.datasets import load_csv

        X, y, features = load_csv(
            iris_csv_with_id, target_col="species", exclude_cols=["id"]
        )
        assert X.shape == (150, 4)
        assert "id" not in features

    def test_scaling_standard(self, iris_csv):
        from dimkit.datasets import load_csv

        X_raw, _, _ = load_csv(iris_csv, target_col="species", scale="none")
        X_sc, _, _ = load_csv(iris_csv, target_col="species", scale="standard")
        # Scaled data should have ~0 mean
        assert abs(X_sc.mean()) < 0.1

    def test_file_not_found(self):
        from dimkit.datasets import load_csv

        with pytest.raises(FileNotFoundError):
            load_csv("/nonexistent/path.csv")

    def test_nan_raises_by_default(self, csv_with_nan):
        from dimkit.datasets import load_csv
        from dimkit.exceptions import ValidationError

        with pytest.raises(ValidationError, match="NaN"):
            load_csv(csv_with_nan)

    def test_nan_imputed_mean(self, csv_with_nan):
        from dimkit.datasets import load_csv

        X, _, _ = load_csv(csv_with_nan, na_strategy="mean")
        assert not np.any(np.isnan(X))

    def test_nan_dropped(self, csv_with_nan):
        from dimkit.datasets import load_csv

        X, _, _ = load_csv(csv_with_nan, na_strategy="drop")
        assert X.shape[0] == 4  # one row dropped
        assert not np.any(np.isnan(X))

    def test_output_dtype_float64(self, iris_csv):
        from dimkit.datasets import load_csv

        X, _, _ = load_csv(iris_csv, target_col="species")
        assert X.dtype == np.float64


class TestLoadDataFrame:

    def test_basic_load(self):
        from dimkit.datasets import load_dataframe, load_iris
        import pandas as pd

        X_orig, y_orig, feat_orig = load_iris()
        df = pd.DataFrame(X_orig, columns=feat_orig)
        df["species"] = y_orig

        X, y, features = load_dataframe(df, target_col="species")
        assert X.shape == (150, 4)
        assert y is not None

    def test_non_dataframe_raises(self):
        from dimkit.datasets import load_dataframe

        with pytest.raises(TypeError, match="DataFrame"):
            load_dataframe(np.array([[1, 2], [3, 4]]))

    def test_exclude_and_scale(self):
        from dimkit.datasets import load_dataframe
        import pandas as pd

        df = pd.DataFrame(
            {
                "id": [1, 2, 3, 4, 5],
                "a": [1.0, 2.0, 3.0, 4.0, 5.0],
                "b": [5.0, 4.0, 3.0, 2.0, 1.0],
                "label": [0, 1, 0, 1, 0],
            }
        )
        X, y, features = load_dataframe(
            df, target_col="label", exclude_cols=["id"], scale="standard"
        )
        assert X.shape == (5, 2)
        assert "id" not in features
        assert abs(X.mean()) < 0.1
