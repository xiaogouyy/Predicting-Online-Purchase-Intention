"""Component E: a form that calls component D's prediction API.

Run from the repository root:
    python -m frontend.app

PREDICTION_API_URL defaults to http://127.0.0.1:8000/predict.
The page runs at http://127.0.0.1:5001 by default.
"""

import math
import os

import requests
from flask import Flask, render_template, request
from pydantic import ValidationError

from api.schemas import PredictRequest, PredictResponse, Session
from notebooks.schema import FEATURE_SPEC

DEFAULT_SESSION = dict(Session.model_config["json_schema_extra"]["example"])

FIELD_LABELS = {
    "Administrative": "Administrative pages",
    "Administrative_Duration": "Time on administrative pages (seconds)",
    "Informational": "Informational pages",
    "Informational_Duration": "Time on informational pages (seconds)",
    "ProductRelated": "Product pages",
    "ProductRelated_Duration": "Time on product pages (seconds)",
    "BounceRates": "Bounce rate",
    "ExitRates": "Exit rate",
    "PageValues": "Page value",
    "SpecialDay": "Special-day proximity",
    "Month": "Month",
    "OperatingSystems": "Operating system code",
    "Browser": "Browser code",
    "Region": "Region code",
    "TrafficType": "Traffic source code",
    "VisitorType": "Visitor type",
    "Weekend": "Weekend visit",
    "threshold": "Decision threshold",
}

GROUPS = [
    {
        "title": "Browsing activity",
        "description": "Page counts and the total time spent on each page type.",
        "names": [
            "Administrative", "Administrative_Duration",
            "Informational", "Informational_Duration",
            "ProductRelated", "ProductRelated_Duration",
        ],
    },
    {
        "title": "Engagement signals",
        "description": "Enter rates as decimals between 0 and 1, for example 0.03 for 3%.",
        "names": ["BounceRates", "ExitRates", "PageValues", "SpecialDay"],
    },
    {
        "title": "Session context",
        "description": "Use the category codes recorded in the original session data.",
        "names": [
            "Month", "VisitorType", "OperatingSystems", "Browser",
            "Region", "TrafficType", "Weekend",
        ],
    },
]


class PredictionServiceError(Exception):
    """A service failure that can be explained without exposing backend details."""

    def __init__(self, message, status_code=502):
        super().__init__(message)
        self.status_code = status_code


def request_prediction(payload, url, timeout):
    """Send one validated session and check the prediction response."""
    try:
        response = requests.post(url, json=payload, timeout=(3, timeout))
    except requests.Timeout as exc:
        raise PredictionServiceError(
            "The prediction took too long. Please try again.", 504
        ) from exc
    except requests.RequestException as exc:
        raise PredictionServiceError(
            "The prediction service is unavailable. Please try again later.", 503
        ) from exc

    if response.status_code == 503:
        raise PredictionServiceError(
            "The prediction model is not ready yet. Please try again later.", 503
        )
    if response.status_code == 422:
        raise PredictionServiceError(
            "The prediction service could not accept these values. Please review the form."
        )
    if response.status_code != 200:
        raise PredictionServiceError("The prediction service could not complete this request.")

    try:
        result = PredictResponse.model_validate(response.json())
        if len(result.predictions) != 1:
            raise ValueError("Expected one prediction")
        probability = result.predictions[0].probability
        if not math.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError("Invalid probability")
        if not math.isfinite(result.threshold) or not 0 <= result.threshold <= 1:
            raise ValueError("Invalid threshold")
        if result.predictions[0].will_purchase != (probability >= result.threshold):
            raise ValueError("The class and probability disagree")
    except (ValueError, ValidationError) as exc:
        raise PredictionServiceError(
            "The prediction service returned an unexpected response. Please try again later."
        ) from exc
    return result


def create_app(config=None):
    """Create a frontend independently of model training and registry startup."""
    app = Flask(__name__)
    app.config.from_mapping(
        PREDICTION_API_URL=os.getenv(
            "PREDICTION_API_URL", "http://127.0.0.1:8000/predict"
        ),
        API_TIMEOUT_SECONDS=15,
        MAX_CONTENT_LENGTH=32 * 1024,
    )
    if config:
        app.config.update(config)

    def page(values=None, threshold="", result=None, errors=None, status=200):
        groups = [
            {
                "title": group["title"],
                "description": group["description"],
                "fields": [
                    {"name": name, "label": FIELD_LABELS[name], **FEATURE_SPEC[name]}
                    for name in group["names"]
                ],
            }
            for group in GROUPS
        ]
        return render_template(
            "index.html",
            groups=groups,
            values=DEFAULT_SESSION if values is None else values,
            threshold=threshold,
            result=result,
            errors=errors or [],
        ), status

    @app.get("/")
    def index():
        return page()

    @app.get("/health")
    def health():
        # This checks the frontend process, not whether the model is loaded.
        return {"status": "ok", "service": "frontend"}

    @app.post("/predict")
    def predict():
        values = request.form.to_dict()
        threshold = values.pop("threshold", "").strip()
        try:
            body = PredictRequest.model_validate({
                "sessions": [values],
                "threshold": threshold if threshold else None,
            })
        except ValidationError as exc:
            errors = [
                f"{FIELD_LABELS.get(str(error['loc'][-1]), 'Session')}: {error['msg']}"
                for error in exc.errors()
            ]
            return page(values, threshold, errors=errors, status=400)

        validated = body.sessions[0].model_dump()
        for name, value in validated.items():
            if FEATURE_SPEC[name]["type"] not in ("int", "float"):
                continue
            try:
                finite = math.isfinite(value)
            except OverflowError:
                finite = False
            if not finite:
                return page(
                    values, threshold,
                    errors=[f"{FIELD_LABELS[name]} must be a finite number."], status=400,
                )

        try:
            result = request_prediction(
                body.model_dump(mode="json", exclude_none=True),
                app.config["PREDICTION_API_URL"],
                app.config["API_TIMEOUT_SECONDS"],
            )
        except PredictionServiceError as exc:
            app.logger.warning("Prediction request failed: %s", exc)
            return page(values, threshold, errors=[str(exc)], status=exc.status_code)
        return page(validated, threshold, result=result)

    return app


app = create_app()


if __name__ == "__main__":
    app.run(
        host=os.getenv("FRONTEND_HOST", "127.0.0.1"),
        port=int(os.getenv("FRONTEND_PORT", "5001")),
        debug=False,
    )
