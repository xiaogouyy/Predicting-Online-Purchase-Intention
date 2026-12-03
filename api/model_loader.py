"""Load the champion model from the MLflow Model Registry (registered by component C)."""

import logging
import re
from dataclasses import dataclass
from typing import Any

import mlflow
from mlflow import MlflowClient

log = logging.getLogger(__name__)

# models:/<name>@<alias>   or   models:/<name>/<version>
_ALIAS_URI = re.compile(r"^models:/(?P<name>[^/@]+)@(?P<alias>[^/@]+)$")
_VERSION_URI = re.compile(r"^models:/(?P<name>[^/@]+)/(?P<version>\d+)$")


@dataclass
class LoadedModel:
    model: Any
    version: str | None


def resolve_version(model_uri: str) -> str | None:
    """Registry version number behind a models:/ URI, or None for other URIs (runs:/, a path)."""
    match = _ALIAS_URI.match(model_uri)
    if match:
        mv = MlflowClient().get_model_version_by_alias(match["name"], match["alias"])
        return str(mv.version)
    match = _VERSION_URI.match(model_uri)
    if match:
        return match["version"]
    return None


def load_model(tracking_uri: str, model_uri: str) -> LoadedModel:
    """Load the model with mlflow.sklearn, so predict_proba is available.

    Raises the MLflow error unchanged if the registry, the model name or the alias does not exist;
    the caller decides whether that is fatal.
    """
    mlflow.set_tracking_uri(tracking_uri)
    version = resolve_version(model_uri)
    model = mlflow.sklearn.load_model(model_uri)
    if not hasattr(model, "predict_proba"):
        raise TypeError(
            f"{model_uri} has no predict_proba; register a scikit-learn classifier"
        )
    log.info("Loaded %s (version %s) from %s", model_uri, version, tracking_uri)
    return LoadedModel(model=model, version=version)
