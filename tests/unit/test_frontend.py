"""Frontend contract and failure handling; no live model or network is needed."""

from html.parser import HTMLParser

import pytest
import requests

from api.schemas import FEATURE_COLUMNS, PredictRequest
from frontend.app import DEFAULT_SESSION, create_app


class FormFields(HTMLParser):
    def __init__(self):
        super().__init__()
        self.names = set()

    def handle_starttag(self, tag, attrs):
        if tag in {"input", "select"}:
            name = dict(attrs).get("name")
            if name:
                self.names.add(name)


class APIResponse:
    def __init__(self, data=None, status_code=200):
        self.data = data
        self.status_code = status_code

    def json(self):
        if isinstance(self.data, Exception):
            raise self.data
        return self.data


def prediction_response(probability=0.82, threshold=0.36):
    return {
        "model_uri": "models:/purchase-intent-stacking@champion",
        "model_version": "1",
        "threshold": threshold,
        "predictions": [{
            "probability": probability,
            "will_purchase": probability >= threshold,
        }],
    }


@pytest.fixture
def client():
    app = create_app({
        "TESTING": True,
        "PREDICTION_API_URL": "http://prediction.test/predict",
    })
    return app.test_client()


def test_form_renders_all_shared_features_without_calling_api(client, monkeypatch):
    def unexpected_call(*args, **kwargs):
        pytest.fail("Opening the form must not require a running prediction service")

    monkeypatch.setattr(requests, "post", unexpected_call)
    response = client.get("/")
    fields = FormFields()
    fields.feed(response.get_data(as_text=True))
    assert response.status_code == 200
    assert fields.names == set(FEATURE_COLUMNS) | {"threshold"}
    assert client.get("/static/style.css").status_code == 200
    assert client.get("/health").json == {"status": "ok", "service": "frontend"}


def test_prediction_uses_actual_api_contract_and_renders_result(client, monkeypatch):
    calls = []

    def post(url, *, json, timeout):
        calls.append((url, json, timeout))
        PredictRequest.model_validate(json)
        return APIResponse(prediction_response())

    monkeypatch.setattr(requests, "post", post)
    response = client.post("/predict", data={**DEFAULT_SESSION, "threshold": ""})
    assert response.status_code == 200
    assert b"82.0" in response.data and b"Purchase predicted" in response.data
    url, payload, timeout = calls[0]
    assert url == "http://prediction.test/predict"
    assert payload == {"sessions": [DEFAULT_SESSION]}
    assert payload["sessions"][0]["Weekend"] is False
    assert timeout == (3, 15)


def test_threshold_override_is_numeric(client, monkeypatch):
    def post(url, *, json, timeout):
        assert json["threshold"] == 0.9
        return APIResponse(prediction_response(probability=0.82, threshold=0.9))

    monkeypatch.setattr(requests, "post", post)
    response = client.post("/predict", data={**DEFAULT_SESSION, "threshold": "0.9"})
    assert response.status_code == 200
    assert b"No purchase predicted" in response.data


@pytest.mark.parametrize("changes", [
    {"ProductRelated": "-1"},
    {"ProductRelated": "1.5"},
    {"ProductRelated": "9" * 400},
    {"ProductRelated_Duration": "inf"},
    {"PageValues": "nan"},
    {"BounceRates": "1.1"},
    {"Browser": "0"},
    {"Month": "Unknown"},
    {"Weekend": "maybe"},
    {"threshold": "1.1"},
    {"Revenue": "True"},
])
def test_invalid_input_is_rejected_before_network_call(client, monkeypatch, changes):
    def unexpected_call(*args, **kwargs):
        pytest.fail("Invalid input must not reach the prediction API")

    monkeypatch.setattr(requests, "post", unexpected_call)
    response = client.post("/predict", data={**DEFAULT_SESSION, **changes})
    assert response.status_code == 400
    assert b'role="alert"' in response.data


def test_missing_input_is_rejected(client, monkeypatch):
    values = dict(DEFAULT_SESSION)
    del values["ProductRelated"]

    def unexpected_call(*args, **kwargs):
        pytest.fail("Incomplete input must not reach the API")

    monkeypatch.setattr(requests, "post", unexpected_call)
    assert client.post("/predict", data=values).status_code == 400


@pytest.mark.parametrize("error,status,text", [
    (requests.Timeout("private details"), 504, b"took too long"),
    (requests.ConnectionError("private details"), 503, b"service is unavailable"),
])
def test_transport_errors_are_explained(client, monkeypatch, error, status, text):
    def post(*args, **kwargs):
        raise error

    monkeypatch.setattr(requests, "post", post)
    response = client.post("/predict", data=DEFAULT_SESSION)
    assert response.status_code == status
    assert text in response.data
    assert b"private details" not in response.data


@pytest.mark.parametrize("api_status,expected", [(503, 503), (422, 502), (500, 502)])
def test_http_errors_keep_form_and_hide_backend_details(client, monkeypatch, api_status, expected):
    monkeypatch.setattr(
        requests, "post",
        lambda *a, **k: APIResponse({"detail": "private backend details"}, api_status),
    )
    response = client.post("/predict", data={**DEFAULT_SESSION, "ProductRelated": "47"})
    assert response.status_code == expected
    assert b'value="47"' in response.data
    assert b"private backend details" not in response.data


@pytest.mark.parametrize("data", [
    ValueError("invalid JSON"),
    {},
    {**prediction_response(), "predictions": []},
    prediction_response(probability=1.2),
    prediction_response(probability=float("inf")),
    prediction_response(threshold=float("nan")),
    {**prediction_response(), "predictions": [{"probability": 0.82, "will_purchase": False}]},
])
def test_malformed_prediction_response_is_handled(client, monkeypatch, data):
    monkeypatch.setattr(requests, "post", lambda *a, **k: APIResponse(data))
    response = client.post("/predict", data=DEFAULT_SESSION)
    assert response.status_code == 502
    assert b"unexpected response" in response.data


def test_invalid_input_is_escaped_in_the_form(client):
    response = client.post(
        "/predict", data={**DEFAULT_SESSION, "ProductRelated": '<script>alert("x")</script>'}
    )
    assert response.status_code == 400
    assert b'<script>alert("x")</script>' not in response.data
    assert b"&lt;script&gt;" in response.data
