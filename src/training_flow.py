"""Training pipeline as a Prefect flow: data -> MLflow runs -> baseline check -> Model Registry.

How to run (from the repo root):
    python src/training_flow.py --quick           # small models, about 1 minute: checks that everything works
    python src/training_flow.py                   # tuned models, a few minutes
    python src/training_flow.py --serve           # keep running and wait for retraining requests
    python src/training_flow.py --trigger drift   # ask the served deployment for a new training run

Steps of the flow (each one is a Prefect task, so it shows up in the Prefect UI):
    1. prepare_data: download (or reuse) the UCI file, check it against the schema, write the train/test split
    2. train-<model>: one MLflow run per model (baseline, logistic regression, RF, XGBoost, KNN, LightGBM, stacking)
    3. check_baseline: the stacking model must have a higher CV AP than the baseline, otherwise the flow fails
    4. register_model: the stacking model becomes the new "champion" in the MLflow Model Registry
    5. reload_api: if API_RELOAD_URL is set, ask the prediction API to load the new champion

The MLflow part is in src/train_mlflow.py, this file only puts the steps in order.
Without PREFECT_API_URL, Prefect starts a temporary local server for the run, so the flow also works
on a laptop. In docker compose, PREFECT_API_URL and MLFLOW_TRACKING_URI point to the two servers.
"""
import argparse
import os
import urllib.error
import urllib.request

import pandas as pd
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from prefect import flow, task
from prefect.cache_policies import NO_CACHE
from prefect.deployments import run_deployment

import data_validation
import train_mlflow

FLOW_NAME = "purchase-intent-training"
DEPLOYMENT_NAME = "retrain"


@task(retries=2, retry_delay_seconds=10)  # the UCI download can fail once in a while
def prepare_data():
    path = data_validation.download_data()
    df = data_validation.validate_data(pd.read_csv(path))
    data_validation.create_splits(df)


# NO_CACHE: the inputs are DataFrames, and every run should really train again
@task(cache_policy=NO_CACHE)
def train_model(name, X, y, quick, tags):
    return train_mlflow.train_and_log(name, X, y, quick, tags)


@task
def check_baseline(results):
    train_mlflow.check_beats_baseline(results["stacking"]["cv_ap_mean"], results["baseline"]["cv_ap_mean"])
    print(f"Stacking CV AP {results['stacking']['cv_ap_mean']:.4f} > "
          f"baseline CV AP {results['baseline']['cv_ap_mean']:.4f}")


@task
def register_model(model_uri):
    return train_mlflow.register_champion(model_uri)


@task
def reload_api(version):
    url = os.getenv("API_RELOAD_URL")
    if not url:
        print("API_RELOAD_URL is not set, the API keeps its current model until it restarts.")
        return
    # the API can ask for a shared token (RELOAD_TOKEN in .env), sent in the X-Reload-Token header
    token = os.getenv("RELOAD_TOKEN")
    headers = {"X-Reload-Token": token} if token else {}
    # a failed reload should not fail the training: the new model is registered anyway
    try:
        request = urllib.request.Request(url, method="POST", headers=headers)
        with urllib.request.urlopen(request, timeout=30) as response:
            print(f"API answered {response.status} after loading version {version}")
    except urllib.error.HTTPError as e:
        # the API was reached but said no (e.g. 401 wrong token, 503 model could not be loaded)
        print(f"API answered {e.code} {e.reason} to the reload of version {version}")
    except OSError as e:
        print(f"Could not reach the API at {url}: {e}")


@flow(name=FLOW_NAME, log_prints=True)
def training_pipeline(quick: bool = False, reason: str = "manual"):
    """Train, compare with the baseline and register the champion. `reason` is saved as an MLflow tag."""
    train_mlflow.setup_mlflow()
    prepare_data()
    X, y = train_mlflow.load_train_data()

    results, model_uris = {}, {}
    for name in train_mlflow.MODEL_NAMES:
        print(f"Training {name} ...")
        results[name], model_uris[name] = train_model.with_options(name=f"train-{name}")(
            name, X, y, quick, {"trigger": reason}
        )

    check_baseline(results)
    version = register_model(model_uris["stacking"])
    reload_api(version)
    return version


def champion_exists():
    train_mlflow.setup_mlflow()
    try:
        MlflowClient().get_model_version_by_alias(train_mlflow.REGISTERED_MODEL_NAME, "champion")
        return True
    except MlflowException:
        return False


def request_retraining(reason="drift"):
    """Start a run of the served "retrain" deployment and return without waiting for it.

    Used by drift monitoring. Needs PREFECT_API_URL and a running `--serve` process.
    """
    flow_run = run_deployment(f"{FLOW_NAME}/{DEPLOYMENT_NAME}", parameters={"reason": reason}, timeout=0)
    print(f"Started flow run '{flow_run.name}' ({flow_run.id}), reason: {reason}")
    return flow_run


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the training pipeline as a Prefect flow.")
    parser.add_argument("--quick", action="store_true", help="use small models for a fast test run")
    parser.add_argument("--serve", action="store_true",
                        help=f"serve the flow as the '{DEPLOYMENT_NAME}' deployment and wait for runs")
    parser.add_argument("--trigger", metavar="REASON", help="start a run of the served deployment")
    parser.add_argument("--skip-if-registered", action="store_true",
                        help="do nothing if a champion model is already in the registry")
    args = parser.parse_args()

    if args.trigger:
        request_retraining(args.trigger)
    elif args.serve:
        # limit=1: if drift is reported twice in a row, the second run waits for the first one
        training_pipeline.serve(name=DEPLOYMENT_NAME, parameters={"quick": args.quick}, limit=1)
    elif args.skip_if_registered and champion_exists():
        print("A champion model is already registered, skipping the training run.")
    else:
        training_pipeline(quick=args.quick)
