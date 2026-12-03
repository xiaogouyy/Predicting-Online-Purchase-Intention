"""Turn raw session records into the exact model input: 17 checked columns in schema order.

Training and serving both call prepare_features(), so a model never sees a frame that
the other side would build differently (column order, Weekend as text, extra id columns).
The learned feature pipeline itself (log, scaling, one-hot) stays inside the model:
session_preprocessing.py (next to this file) and src/model_pipeline.py.

    X, y = load_split("data/processed/train_raw.csv")   # training
    X = prepare_features(pd.DataFrame(records))         # API / simulator / monitoring
"""

import pandas as pd

try:  # run from notebooks/, or with notebooks/ on sys.path (tests, Docker)
    from schema import (AUDIT_COLUMNS, CODE_COLUMNS, COUNT_COLUMNS, FEATURE_COLUMNS, NUMERICAL_FEATURES, TARGET,
                        SchemaError, validate_features)
except ModuleNotFoundError:  # imported from the repo root as notebooks.preprocessing
    from notebooks.schema import (AUDIT_COLUMNS, CODE_COLUMNS, COUNT_COLUMNS, FEATURE_COLUMNS, NUMERICAL_FEATURES, TARGET,
                            SchemaError, validate_features)

NUMERIC_COLUMNS = NUMERICAL_FEATURES + CODE_COLUMNS

_BOOL_TEXT = {"true": True, "false": False, "1": True, "0": False, "1.0": True, "0.0": False}


def _coerce_weekend(series):
    """Accept True/False, 0/1 and their text forms (HTML forms, CSV, Postgres)."""
    if pd.api.types.is_bool_dtype(series):
        return series
    mapped = series.map(lambda v: _BOOL_TEXT.get(str(v).strip().lower()))
    # anything that is not a recognised boolean stays as it was, so validation reports it
    return mapped.astype(bool) if mapped.notna().all() else series


def prepare_features(df):
    """Return a validated copy with exactly the 17 features in schema order.

    Drops Revenue and audit columns (source_row_id), coerces Weekend and numbers sent as
    text, casts counts and codes to int, then raises schema.SchemaError if anything is still wrong.
    """
    X = df.drop(columns=[TARGET, *AUDIT_COLUMNS], errors="ignore").copy()
    if "Weekend" in X:
        X["Weekend"] = _coerce_weekend(X["Weekend"])
    for col in NUMERIC_COLUMNS:
        if col in X and not pd.api.types.is_numeric_dtype(X[col]):
            X[col] = _to_number(X[col])
    validate_features(X)
    for col in COUNT_COLUMNS + CODE_COLUMNS:
        X[col] = X[col].astype("int64")
    return X[FEATURE_COLUMNS]


def _to_number(series):
    converted = pd.to_numeric(series, errors="coerce")
    # keep the original values if some cannot be parsed, so the error names the column
    return converted if converted.notna().sum() == series.notna().sum() else series


def split_xy(df):
    """Features (validated, schema order) and the target as 0/1 integers."""
    if TARGET not in df:
        raise SchemaError([f"Missing columns: ['{TARGET}']"])
    X = prepare_features(df)
    y = df[TARGET]
    # check the raw values before casting: astype(int) would silently turn 0.5 into 0
    if y.isna().any() or not set(pd.unique(y)) <= {0, 1}:
        raise SchemaError([f"{TARGET}: must be boolean or 0/1 without missing values."])
    return X, y.astype(int).to_numpy()


def load_split(path):
    """Read train_raw.csv / test_raw.csv (written by data_validation.py) as X, y."""
    return split_xy(pd.read_csv(path))
