"""Loading the champion from a real (temporary) MLflow registry, as the API does at startup."""

import mlflow
import pytest
from conftest import ROOT
from mlflow import MlflowClient
from session_preprocessing import make_preprocessing_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from api.model_loader import load_model, resolve_version

NAME = "purchase-intent-test"


@pytest.fixture
def registry(tmp_path, X_y):
    """A temporary SQLite registry with two versions; alias champion points to version 2."""
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    mlflow.set_tracking_uri(uri)
    # keep model files in tmp_path too, not in ./mlruns
    mlflow.create_experiment(
        "api-tests", artifact_location=(tmp_path / "artifacts").as_uri()
    )
    mlflow.set_experiment("api-tests")
    X, y = X_y
    for _ in range(2):
        model = Pipeline(
            [
                ("prep", make_preprocessing_pipeline(include_pagevalues=True)),
                ("clf", LogisticRegression(max_iter=500)),
            ]
        ).fit(X, y)
        with mlflow.start_run():
            # logged exactly like src/train_mlflow.py logs the champion
            info = mlflow.sklearn.log_model(
                model,
                name="model",
                serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
                code_paths=[str(ROOT / "notebooks" / "session_preprocessing.py")],
            )
        mlflow.register_model(info.model_uri, NAME)
    MlflowClient().set_registered_model_alias(NAME, "champion", "2")
    return uri


def test_champion_alias_is_loaded_with_its_version(registry, X_y):
    X, _ = X_y
    loaded = load_model(registry, f"models:/{NAME}@champion")
    assert loaded.version == "2"
    proba = loaded.model.predict_proba(X.head(5))
    assert proba.shape == (5, 2)


def test_version_uri_resolves_without_registry_lookup():
    assert resolve_version(f"models:/{NAME}/7") == "7"
    assert resolve_version("runs:/abc123/model") is None


def test_missing_alias_raises(registry):
    with pytest.raises(mlflow.exceptions.MlflowException):
        load_model(registry, f"models:/{NAME}@does-not-exist")
