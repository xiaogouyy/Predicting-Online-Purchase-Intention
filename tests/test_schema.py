"""Unit tests for notebooks/schema.py, the shared 17-feature schema (component B)."""
import sys

import numpy as np
import pytest
from conftest import ROOT, make_sessions

import schema
from schema import FEATURE_COLUMNS, MONTHS, VISITOR_TYPES, SchemaError, check_features, validate_features


def test_schema_has_the_17_uci_features_once_each():
    assert len(FEATURE_COLUMNS) == 17
    assert len(set(FEATURE_COLUMNS)) == 17
    assert schema.TARGET not in FEATURE_COLUMNS
    assert sorted(schema.NUMERICAL_FEATURES + schema.CATEGORICAL_FEATURES) == sorted(FEATURE_COLUMNS)
    # the synthetic test data uses the same columns in the same order
    assert list(make_sessions(5).drop(columns="Revenue").columns) == FEATURE_COLUMNS


def test_valid_sessions_pass_with_and_without_target(sessions):
    assert check_features(sessions, require_target=True) == []
    assert check_features(sessions.drop(columns="Revenue")) == []
    assert validate_features(sessions, require_target=True) is sessions


def _set(col, value):
    def corrupt(df):
        df[col] = df[col].astype(object if isinstance(value, str) else float)
        df.loc[df.index[0], col] = value
        return df
    return corrupt


@pytest.mark.parametrize("corrupt, message", [
    (lambda df: df.drop(columns="PageValues"), "Missing columns: ['PageValues']"),
    (lambda df: df.assign(session_id=1), "Unexpected columns: ['session_id']"),
    (_set("ProductRelated_Duration", -1.0), "ProductRelated_Duration: values below 0"),
    (_set("BounceRates", 1.5), "BounceRates: values above 1"),
    (_set("Browser", 0), "Browser: values below 1"),
    (_set("Administrative", 2.5), "Administrative: must contain whole numbers"),
    (_set("Month", "Jun"), "Month: unknown categories ['Jun']"),
    (_set("VisitorType", "Bot"), "VisitorType: unknown categories ['Bot']"),
    (_set("ExitRates", np.nan), "ExitRates: 1 missing value(s)"),
    (_set("PageValues", np.inf), "PageValues: contains inf"),
    (lambda df: df.assign(Weekend=df["Weekend"].astype(str)), "Weekend: must be boolean"),
    (lambda df: df.assign(Revenue=df["Revenue"] + 1), "Revenue: must be boolean or 0/1"),
    # the guideline's data-validation examples: required columns present, no missing target
    (lambda df: df.drop(columns="Revenue"), "Missing columns: ['Revenue']"),
    (_set("Revenue", np.nan), "Revenue: 1 missing value(s)"),
])
def test_each_kind_of_bad_input_is_reported(corrupt, message, sessions):
    errors = check_features(corrupt(sessions.copy()), require_target=True)
    assert any(message in e for e in errors), errors


def test_validate_reports_every_problem_at_once(sessions):
    bad = sessions.drop(columns="Region").copy()
    bad.loc[0, "BounceRates"] = 2.0
    bad["Month"] = bad["Month"].replace("May", "Mayy")
    with pytest.raises(SchemaError) as info:
        validate_features(bad, require_target=True)
    assert len(info.value.errors) == 3
    assert isinstance(info.value, ValueError)  # callers that catch ValueError keep working


def test_source_row_id_is_allowed_but_other_extras_need_allow_extra(sessions):
    assert check_features(sessions.assign(source_row_id=range(len(sessions))), require_target=True) == []
    assert check_features(sessions.assign(note="x"), require_target=True, allow_extra=True) == []


def test_prediction_api_uses_the_same_schema():
    """Contract with component D: the API must accept exactly these 17 fields."""
    sys.path.insert(0, str(ROOT))
    api_schemas = pytest.importorskip("api.schemas")
    session = api_schemas.Session
    assert set(session.model_fields) == set(FEATURE_COLUMNS)
    assert list(session.model_fields["Month"].annotation.__args__) == MONTHS
    assert list(session.model_fields["VisitorType"].annotation.__args__) == VISITOR_TYPES
