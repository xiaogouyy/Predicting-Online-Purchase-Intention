"""Register a small model as purchase-intent-stacking@champion for the API integration test.

CI cannot use the real champion (no UCI data, training takes minutes), so it registers a
logistic regression trained on synthetic sessions, logged exactly like src/train_mlflow.py
logs the real model. The API container then loads it through the same registry code path.

    python tests/integration/register_test_model.py <directory>
"""

import sys
from pathlib import Path

import mlflow
from mlflow import MlflowClient
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "notebooks"))

from conftest import make_sessions  # noqa: E402 - needs the sys.path lines above
from session_preprocessing import make_preprocessing_pipeline  # noqa: E402

NAME = "purchase-intent-stacking"


def main(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{directory / 'mlflow.db'}")
    mlflow.create_experiment(
        "api-integration", artifact_location=(directory / "artifacts").as_uri()
    )
    mlflow.set_experiment("api-integration")

    data = make_sessions(n=600, seed=3)
    X, y = data.drop(columns="Revenue"), data["Revenue"]
    model = Pipeline(
        [
            ("prep", make_preprocessing_pipeline(include_pagevalues=True)),
            ("clf", LogisticRegression(max_iter=1000)),
        ]
    ).fit(X, y)

    with mlflow.start_run():
        info = mlflow.sklearn.log_model(
            model,
            name="model",
            serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
            code_paths=[str(ROOT / "notebooks" / "session_preprocessing.py")],
        )
    version = mlflow.register_model(info.model_uri, NAME)
    MlflowClient().set_registered_model_alias(NAME, "champion", version.version)
    print(f"Registered {NAME} version {version.version} as champion in {directory}")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
