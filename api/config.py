"""Settings for the prediction API, read from environment variables.

Every setting has a default that works on a laptop, so `uvicorn api.main:app` runs
without any setup. docker-compose overrides them for the full stack.
"""

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Settings:
    # MLflow registry that holds the champion model (component C)
    mlflow_tracking_uri: str
    model_uri: str
    # Probability above which a session is labelled "will purchase".
    # 0.36 is the F1-optimal threshold chosen on the training folds in 09_fine_tuning.ipynb.
    decision_threshold: float
    # Most sessions accepted in one /predict call
    max_batch_size: int


def get_settings() -> Settings:
    return Settings(
        mlflow_tracking_uri=os.getenv(
            "MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}"
        ),
        model_uri=os.getenv("MODEL_URI", "models:/purchase-intent-stacking@champion"),
        decision_threshold=float(os.getenv("DECISION_THRESHOLD", "0.36")),
        max_batch_size=int(os.getenv("MAX_BATCH_SIZE", "1000")),
    )
