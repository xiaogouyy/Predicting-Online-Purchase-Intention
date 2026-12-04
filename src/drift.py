"""Data drift between the training data and the sessions the API has scored (component F).

Reference data: the training split, data/processed/train_raw.csv.
Current data:   the latest rows of the API's `predictions` table (api/db.py), one row per session.

Evidently compares each of the 17 input features of the two sets with a statistical test
(K-S or chi-squared on small samples, Wasserstein or Jensen-Shannon distance on large ones)
and says which features have drifted. Retraining is due when the share of drifted features
reaches DRIFT_SHARE_THRESHOLD (default 0.3, about 5 of the 17 features).

If Evidently cannot be imported (the current release still imports a function that pandas 3
removed), the same tests with the same thresholds are computed with scipy, and
`result.engine` says which one ran.

    from drift import compute_drift, load_reference
    result = compute_drift(load_reference(), current_df)
    result.drift_detected, result.share_drifted, result.drifted_columns()

Try it without the database (needs data/processed/train_raw.csv, see data/README.md):
    python src/drift.py --demo

The monitoring flow (reads the database on a schedule, stores the results, asks for
retraining) is built on top of this module.
"""

import argparse
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
# The shared schema lives in notebooks/, so `python src/drift.py` works from the repo root
# (same bootstrap as src/data_validation.py)
sys.path.insert(0, str(ROOT / "notebooks"))
from schema import CATEGORICAL_FEATURES, FEATURE_COLUMNS, FEATURE_SPEC, NUMERICAL_FEATURES  # noqa: E402

DEFAULT_REFERENCE_PATH = ROOT / "data" / "processed" / "train_raw.csv"
DEFAULT_SHARE_THRESHOLD = 0.3
# Below this many current sessions the statistical tests say little, so no drift decision is made
DEFAULT_MIN_ROWS = 100


class NotEnoughDataError(ValueError):
    """Too few current sessions to test for drift."""


@dataclass
class ColumnDrift:
    column: str
    column_type: str | None  # "num" or "cat"
    stattest: str | None  # e.g. "K-S p_value", "Wasserstein distance (normed)"
    score: float | None  # p-value or distance, depending on the test
    drifted: bool | None  # None if this Evidently version does not report it per column


@dataclass
class DriftResult:
    n_reference: int
    n_current: int
    n_columns: int
    n_drifted: int
    share_drifted: float
    threshold: float
    columns: dict[str, ColumnDrift] = field(default_factory=dict)
    engine: str = "evidently"  # "evidently" or "scipy" (fallback, same tests)
    note: str | None = None

    @property
    def drift_detected(self) -> bool:
        return self.share_drifted >= self.threshold

    def drifted_columns(self) -> list[str]:
        return [c for c in FEATURE_COLUMNS if c in self.columns and self.columns[c].drifted]

    def summary(self) -> str:
        verdict = "DRIFT" if self.drift_detected else "no drift"
        names = ", ".join(self.drifted_columns()) or "-"
        return (
            f"{verdict}: {self.n_drifted}/{self.n_columns} features drifted "
            f"(share {self.share_drifted:.2f}, threshold {self.threshold:.2f}; "
            f"{self.n_current} current vs {self.n_reference} reference sessions, {self.engine}). "
            f"Drifted: {names}"
        )


def share_threshold() -> float:
    return float(os.getenv("DRIFT_SHARE_THRESHOLD", DEFAULT_SHARE_THRESHOLD))


def load_reference(path: str | Path | None = None) -> pd.DataFrame:
    """Training sessions used as the 'normal' data. REFERENCE_DATA_PATH overrides the default file."""
    path = Path(path or os.getenv("REFERENCE_DATA_PATH", DEFAULT_REFERENCE_PATH))
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Build the split first: python src/data_validation.py")
    return prepare_frame(pd.read_csv(path))


def _as_bool(s: pd.Series) -> pd.Series:
    # SQLite returns booleans as 0/1 and a CSV can hold "True"/"False": map all of them to True/False
    if pd.api.types.is_bool_dtype(s):
        return s
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(bool)
    return s.astype(str).str.strip().str.lower().map({"true": True, "false": False, "1": True, "0": False})


def prepare_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Keep the 17 features and give them the same types in every source.

    Numerical features become floats. Categorical features (month, visitor type, weekend and the
    integer codes) become strings, so that e.g. browser 2 from Postgres and 2.0 from a CSV match.
    """
    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing feature columns: {missing}")
    out = pd.DataFrame(index=df.index)
    for col in FEATURE_COLUMNS:
        s = df[col]
        kind = FEATURE_SPEC[col]["type"]
        if col in NUMERICAL_FEATURES:
            out[col] = s.astype(float)
        elif kind == "bool":
            out[col] = _as_bool(s).astype(str)
        elif kind == "int":
            out[col] = s.astype("int64").astype(str)
        else:
            out[col] = s.astype(str)
    return out.reset_index(drop=True)


def _run_evidently(reference: pd.DataFrame, current: pd.DataFrame) -> dict:
    """Run Evidently's data drift preset and return the report as a dict.

    Tries the report with per-column details first (`evidently.legacy` in 0.7+, top level in older
    versions), then the new API. Raises ImportError if no Evidently version can run here.
    """
    errors = []
    for runner in (_run_evidently_legacy, _run_evidently_new_api):
        try:
            return runner(reference, current)
        except ImportError as e:  # not installed, or an import inside Evidently fails
            errors.append(f"{runner.__name__}: {e}")
    raise ImportError("; ".join(errors))


def _run_evidently_legacy(reference: pd.DataFrame, current: pd.DataFrame) -> dict:
    try:
        from evidently.legacy.metric_preset import DataDriftPreset
        from evidently.legacy.pipeline.column_mapping import ColumnMapping
        from evidently.legacy.report import Report
    except ImportError:
        from evidently.metric_preset import DataDriftPreset
        from evidently.pipeline.column_mapping import ColumnMapping
        from evidently.report import Report

    mapping = ColumnMapping(
        target=None,
        prediction=None,
        numerical_features=NUMERICAL_FEATURES,
        categorical_features=CATEGORICAL_FEATURES,
    )
    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=reference, current_data=current, column_mapping=mapping)
    return report.as_dict()


def _run_evidently_new_api(reference: pd.DataFrame, current: pd.DataFrame) -> dict:
    from evidently import DataDefinition, Dataset, Report
    from evidently.presets import DataDriftPreset

    definition = DataDefinition(numerical_columns=NUMERICAL_FEATURES, categorical_columns=CATEGORICAL_FEATURES)
    ref = Dataset.from_pandas(reference, data_definition=definition)
    cur = Dataset.from_pandas(current, data_definition=definition)
    snapshot = Report([DataDriftPreset()]).run(current_data=cur, reference_data=ref)
    return snapshot.dict()


def _number(value) -> float | None:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if np.isfinite(value) else None


def parse_report(report: dict, threshold: float, n_reference: int, n_current: int) -> DriftResult:
    """Turn an Evidently report dict (old or new format) into a DriftResult."""
    metrics = report.get("metrics", [])

    # Old format: a "DataDriftTable" metric with one entry per column
    for m in metrics:
        if m.get("metric") == "DataDriftTable":
            by_column = m["result"]["drift_by_columns"]
            columns = {
                name: ColumnDrift(
                    column=name,
                    column_type=info.get("column_type"),
                    stattest=info.get("stattest_name"),
                    score=_number(info.get("drift_score")),
                    drifted=bool(info.get("drift_detected")),
                )
                for name, info in by_column.items()
            }
            n_drifted = sum(bool(c.drifted) for c in columns.values())
            n_columns = len(columns)
            return DriftResult(
                n_reference, n_current, n_columns, n_drifted, n_drifted / n_columns, threshold, columns
            )

    # New format: "DriftedColumnsCount" for the totals, "ValueDrift(column=...)" for each score
    count = None
    columns = {}
    for m in metrics:
        metric_id = str(m.get("metric_id", ""))
        if metric_id.startswith("DriftedColumnsCount"):
            count = m["value"]
        elif metric_id.startswith("ValueDrift(column="):
            name = metric_id[len("ValueDrift(column="):].split(",")[0].rstrip(")")
            columns[name] = ColumnDrift(name, None, None, _number(m.get("value")), None)
    if count is None:
        raise ValueError("The Evidently report has no data drift metric")
    n_columns = len(columns) or len(FEATURE_COLUMNS)
    return DriftResult(
        n_reference, n_current, n_columns, int(count["count"]), float(count["share"]), threshold, columns
    )


def scipy_drift(reference: pd.DataFrame, current: pd.DataFrame) -> dict[str, ColumnDrift]:
    """Evidently's default drift tests, computed with scipy. Inputs come from prepare_frame().

    Up to 1,000 reference rows: K-S test for numerical features with more than 5 values,
    chi-squared test otherwise; drift if p < 0.05. Above 1,000 rows: normed Wasserstein
    distance (numerical) or Jensen-Shannon distance (categorical); drift if distance >= 0.1.
    """
    from scipy import stats
    from scipy.spatial.distance import jensenshannon

    small = len(reference) <= 1000
    columns = {}
    for col in FEATURE_COLUMNS:
        ref, cur = reference[col], current[col]
        kind = "num" if col in NUMERICAL_FEATURES else "cat"
        continuous = kind == "num" and ref.nunique() > 5
        if small and continuous:
            name, score = "K-S p_value", float(stats.ks_2samp(ref, cur).pvalue)
            drifted = score < 0.05
        elif small:
            groups = np.r_[np.zeros(len(ref)), np.ones(len(cur))]
            table = pd.crosstab(pd.concat([ref, cur], ignore_index=True).to_numpy(), groups)
            score = float(stats.chi2_contingency(table).pvalue) if table.shape[0] > 1 else 1.0
            name, drifted = "chi-square p_value", score < 0.05
        elif continuous:
            std = float(ref.std())
            score = float(stats.wasserstein_distance(ref, cur)) / std if std > 0 else 0.0
            name, drifted = "Wasserstein distance (normed)", score >= 0.1
        else:
            levels = sorted(set(ref) | set(cur))
            p_ref = ref.value_counts(normalize=True).reindex(levels, fill_value=0)
            p_cur = cur.value_counts(normalize=True).reindex(levels, fill_value=0)
            name, score = "Jensen-Shannon distance", float(jensenshannon(p_ref, p_cur))
            drifted = score >= 0.1
        columns[col] = ColumnDrift(col, kind, name, score, bool(drifted))
    return columns


def compute_drift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    threshold: float | None = None,
    min_rows: int = DEFAULT_MIN_ROWS,
) -> DriftResult:
    """Compare the current sessions with the reference sessions, feature by feature."""
    threshold = share_threshold() if threshold is None else threshold
    if len(current) < min_rows:
        raise NotEnoughDataError(f"Only {len(current)} current sessions, need at least {min_rows}")
    reference, current = prepare_frame(reference), prepare_frame(current)
    try:
        report = _run_evidently(reference, current)
    except ImportError as e:
        columns = scipy_drift(reference, current)
        n_drifted = sum(c.drifted for c in columns.values())
        return DriftResult(
            len(reference), len(current), len(columns), n_drifted, n_drifted / len(columns), threshold,
            columns, engine="scipy", note=f"Evidently could not run, same tests computed with scipy ({e})",
        )
    return parse_report(report, threshold, len(reference), len(current))


def simulate_drift(df: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """A copy of the sessions with a clear shift, for demos and tests.

    Sessions look like holiday traffic: more product pages, longer visits, higher page values,
    fewer bounces and exits, almost all in November and from new visitors (7 of the 17 features).
    """
    rng = np.random.default_rng(seed)
    out = df.copy()
    out["ProductRelated"] = (out["ProductRelated"] * 2 + 10).astype(int)
    out["ProductRelated_Duration"] = out["ProductRelated_Duration"] * 2.5 + 300
    out["PageValues"] = out["PageValues"] * 3 + rng.exponential(10, len(out))
    out["BounceRates"] = out["BounceRates"] * 0.3
    out["ExitRates"] = out["ExitRates"] * 0.5
    out["Month"] = np.where(rng.random(len(out)) < 0.9, "Nov", out["Month"])
    out["VisitorType"] = np.where(rng.random(len(out)) < 0.7, "New_Visitor", out["VisitorType"])
    return out


def _demo():
    reference = load_reference()
    sample = reference.sample(frac=0.5, random_state=1)
    rest = reference.drop(sample.index)
    print("Same distribution (two halves of the training data):")
    print(" ", compute_drift(rest, sample, min_rows=1).summary())
    print("Simulated holiday traffic:")
    print(" ", compute_drift(rest, simulate_drift(sample), min_rows=1).summary())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Data drift check with Evidently (component F).")
    parser.add_argument("--current", help="CSV of current sessions with the 17 feature columns")
    parser.add_argument("--reference", help="CSV of reference sessions (default: train_raw.csv)")
    parser.add_argument("--demo", action="store_true", help="compare the training data with a shifted copy of it")
    args = parser.parse_args()
    if args.demo:
        _demo()
    elif args.current:
        print(compute_drift(load_reference(args.reference), pd.read_csv(args.current)).summary())
    else:
        parser.print_help()
