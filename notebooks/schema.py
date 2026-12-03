"""Shared data schema: the 17 input features of the UCI Online Shoppers dataset.

This module is the single source of truth for column names, types and allowed values.
Training (src/data_validation.py, train*.py), the prediction API, the traffic simulator
and drift monitoring should import from here instead of writing the list again.

    from schema import FEATURE_COLUMNS, validate_features            # notebooks/ on sys.path (tests, Docker)
    from notebooks.schema import FEATURE_COLUMNS, validate_features  # code run from the repo root

Print the schema as JSON (e.g. for the README or another service):
    python notebooks/schema.py
"""

import json

import numpy as np
import pandas as pd

TARGET = "Revenue"

# Feature groups (UCI names and spellings, e.g. "June" not "Jun")
COUNT_COLUMNS = ["Administrative", "Informational", "ProductRelated"]
DURATION_COLUMNS = [f"{c}_Duration" for c in COUNT_COLUMNS]
RATE_COLUMNS = ["BounceRates", "ExitRates", "SpecialDay"]  # bounded to [0, 1]
CODE_COLUMNS = ["OperatingSystems", "Browser", "Region", "TrafficType"]  # integer labels >= 1
# All 12 months are allowed; the UCI file itself has no Jan or Apr sessions
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
VISITOR_TYPES = ["Returning_Visitor", "New_Visitor", "Other"]

# The 17 inputs, in the column order of the UCI file
FEATURE_COLUMNS = [
    "Administrative", "Administrative_Duration",
    "Informational", "Informational_Duration",
    "ProductRelated", "ProductRelated_Duration",
    "BounceRates", "ExitRates", "PageValues", "SpecialDay",
    "Month", "OperatingSystems", "Browser", "Region", "TrafficType",
    "VisitorType", "Weekend",
]

# Columns that may sit next to the features in our own files but are never model inputs
AUDIT_COLUMNS = ["source_row_id"]

# Split used by monitoring (Evidently column mapping): measured quantities vs labels
NUMERICAL_FEATURES = COUNT_COLUMNS + DURATION_COLUMNS + ["BounceRates", "ExitRates", "PageValues", "SpecialDay"]
NUMERICAL_FEATURES = [c for c in FEATURE_COLUMNS if c in NUMERICAL_FEATURES]
CATEGORICAL_FEATURES = [c for c in FEATURE_COLUMNS if c not in NUMERICAL_FEATURES]

# Machine-readable rules, one entry per feature
FEATURE_SPEC = {}
for _col in COUNT_COLUMNS:
    FEATURE_SPEC[_col] = {"type": "int", "min": 0}
for _col in DURATION_COLUMNS + ["PageValues"]:
    FEATURE_SPEC[_col] = {"type": "float", "min": 0}
for _col in RATE_COLUMNS:
    FEATURE_SPEC[_col] = {"type": "float", "min": 0, "max": 1}
for _col in CODE_COLUMNS:
    FEATURE_SPEC[_col] = {"type": "int", "min": 1}
FEATURE_SPEC["Month"] = {"type": "category", "allowed": MONTHS}
FEATURE_SPEC["VisitorType"] = {"type": "category", "allowed": VISITOR_TYPES}
FEATURE_SPEC["Weekend"] = {"type": "bool"}
FEATURE_SPEC = {c: FEATURE_SPEC[c] for c in FEATURE_COLUMNS}  # keep the UCI order
del _col

assert len(FEATURE_COLUMNS) == 17 and set(FEATURE_SPEC) == set(FEATURE_COLUMNS)


class SchemaError(ValueError):
    """Raised when a DataFrame does not match the schema. `errors` lists every problem."""

    def __init__(self, errors):
        self.errors = list(errors)
        super().__init__("Schema check failed:\n- " + "\n- ".join(self.errors))


def _is_number(series):
    return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)


def check_features(df, require_target=False, allow_extra=False):
    """Return a list of schema problems (empty list = valid). Never raises.

    require_target: the frame must also hold Revenue (bool, or 0/1 integers).
    allow_extra:    other columns are ignored instead of reported.
    """
    errors = []
    if not isinstance(df, pd.DataFrame):
        return ["Input must be a pandas DataFrame."]
    if not df.columns.is_unique:
        dupes = sorted(set(df.columns[df.columns.duplicated()]))
        return [f"Duplicate column names: {dupes}"]

    expected = FEATURE_COLUMNS + ([TARGET] if require_target else [])
    missing = [c for c in expected if c not in df.columns]
    if missing:
        errors.append(f"Missing columns: {missing}")
    if not allow_extra:
        extra = [c for c in df.columns if c not in expected and c not in AUDIT_COLUMNS]
        if extra:
            errors.append(f"Unexpected columns: {extra}")
    if df.empty:
        errors.append("The DataFrame has no rows.")
    present = [c for c in expected if c in df.columns]

    n_missing = df[present].isna().sum()
    for col, n in n_missing[n_missing > 0].items():
        errors.append(f"{col}: {int(n)} missing value(s).")

    for col in [c for c in FEATURE_COLUMNS if c in df.columns]:
        spec = FEATURE_SPEC[col]
        s = df[col].dropna()
        if spec["type"] in ("int", "float"):
            if not _is_number(df[col]):
                errors.append(f"{col}: must be numeric, got dtype {df[col].dtype}.")
                continue
            values = s.to_numpy(dtype=float)
            if not np.isfinite(values).all():
                errors.append(f"{col}: contains inf.")
                continue
            if spec["type"] == "int" and (values % 1 != 0).any():
                errors.append(f"{col}: must contain whole numbers.")
            if (values < spec["min"]).any():
                errors.append(f"{col}: values below {spec['min']}.")
            if "max" in spec and (values > spec["max"]).any():
                errors.append(f"{col}: values above {spec['max']}.")
        elif spec["type"] == "category":
            bad = sorted(set(s.astype(str)) - set(spec["allowed"]))
            if bad:
                errors.append(f"{col}: unknown categories {bad[:5]}.")
        elif spec["type"] == "bool" and not pd.api.types.is_bool_dtype(df[col]):
            errors.append(f"{col}: must be boolean, got dtype {df[col].dtype}.")

    if require_target and TARGET in df.columns:
        y = df[TARGET].dropna()
        if not (pd.api.types.is_bool_dtype(y) or (_is_number(y) and set(y.unique()) <= {0, 1})):
            errors.append(f"{TARGET}: must be boolean or 0/1.")
    return errors


def validate_features(df, require_target=False, allow_extra=False):
    """Raise SchemaError listing every problem; return df unchanged when valid."""
    errors = check_features(df, require_target=require_target, allow_extra=allow_extra)
    if errors:
        raise SchemaError(errors)
    return df


def schema_as_dict():
    """JSON-friendly description of the schema (for docs and other services)."""
    return {
        "target": TARGET,
        "features": FEATURE_SPEC,
        "numerical_features": NUMERICAL_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
    }


if __name__ == "__main__":
    print(json.dumps(schema_as_dict(), indent=2))
