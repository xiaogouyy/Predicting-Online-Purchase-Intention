"""Unit tests for src/drift.py (component F: data drift with Evidently)."""

import subprocess
import sys

import pandas as pd
import pytest

import drift
from conftest import ROOT, make_sessions
from drift import (
    NotEnoughDataError,
    compute_drift,
    parse_report,
    prepare_frame,
    scipy_drift,
    simulate_drift,
)
from schema import FEATURE_COLUMNS


def _features(n, seed):
    return make_sessions(n=n, seed=seed).drop(columns="Revenue")


def test_prepare_frame_gives_the_same_types_for_every_source():
    df = _features(5, seed=0)
    from_sqlite = df.copy()
    from_sqlite["Weekend"] = from_sqlite["Weekend"].astype(int)  # SQLite stores booleans as 0/1
    from_sqlite["Browser"] = from_sqlite["Browser"].astype(float)  # a CSV can turn codes into floats
    from_sqlite["request_id"] = "abc"  # extra columns of the predictions table are dropped
    pd.testing.assert_frame_equal(prepare_frame(df), prepare_frame(from_sqlite))
    out = prepare_frame(df)
    assert list(out.columns) == FEATURE_COLUMNS
    assert set(out["Weekend"]) <= {"True", "False"}
    assert out["PageValues"].dtype == float


def test_prepare_frame_rejects_missing_features():
    with pytest.raises(ValueError, match="PageValues"):
        prepare_frame(_features(5, seed=0).drop(columns="PageValues"))


def test_too_few_current_sessions_gives_no_decision():
    with pytest.raises(NotEnoughDataError):
        compute_drift(_features(200, seed=0), _features(10, seed=1), min_rows=100)


def _old_format_report(drifted):
    """Shape of Evidently's DataDriftTable result (evidently.legacy / Evidently <= 0.6)."""
    return {
        "metrics": [
            {"metric": "DatasetDriftMetric", "result": {"dataset_drift": False}},
            {
                "metric": "DataDriftTable",
                "result": {
                    "drift_by_columns": {
                        col: {
                            "column_type": "num",
                            "stattest_name": "K-S p_value",
                            "drift_score": 0.001 if col in drifted else 0.6,
                            "drift_detected": col in drifted,
                        }
                        for col in FEATURE_COLUMNS
                    }
                },
            },
        ]
    }


def test_parse_old_format_counts_drifted_features():
    drifted = ["PageValues", "ProductRelated", "Month", "VisitorType", "ExitRates", "Region"]
    result = parse_report(_old_format_report(drifted), threshold=0.3, n_reference=1000, n_current=500)
    assert result.n_columns == 17
    assert result.n_drifted == 6
    assert result.share_drifted == pytest.approx(6 / 17)
    assert result.drift_detected  # 6/17 = 0.35 >= 0.3
    assert result.drifted_columns() == [c for c in FEATURE_COLUMNS if c in drifted]
    assert result.columns["PageValues"].score == pytest.approx(0.001)
    assert "PageValues" in result.summary()


def test_drift_below_the_threshold_does_not_trigger():
    result = parse_report(_old_format_report(["Region"]), threshold=0.3, n_reference=1000, n_current=500)
    assert result.n_drifted == 1
    assert not result.drift_detected


def test_parse_new_format():
    report = {
        "metrics": [
            {"metric_id": "DriftedColumnsCount(drift_share=0.5)", "value": {"count": 3.0, "share": 3 / 17}},
            *[{"metric_id": f"ValueDrift(column={c})", "value": 0.2} for c in FEATURE_COLUMNS],
        ]
    }
    result = parse_report(report, threshold=0.3, n_reference=100, n_current=100)
    assert result.n_drifted == 3
    assert result.n_columns == 17
    assert not result.drift_detected
    assert result.columns["Month"].score == pytest.approx(0.2)


def test_report_without_drift_metric_is_an_error():
    with pytest.raises(ValueError):
        parse_report({"metrics": []}, threshold=0.3, n_reference=1, n_current=1)


def test_simulated_drift_changes_the_features_it_should():
    df = _features(300, seed=0)
    shifted = simulate_drift(df)
    assert shifted["PageValues"].mean() > df["PageValues"].mean()
    assert (shifted["Month"] == "Nov").mean() > 0.8
    assert shifted["ExitRates"].mean() < df["ExitRates"].mean()
    assert len(shifted) == len(df)


# End-to-end: Evidently where it runs, otherwise the scipy fallback (same tests)


def test_same_distribution_is_not_drift():
    result = compute_drift(_features(600, seed=1), _features(600, seed=2), threshold=0.3)
    assert result.n_columns == 17
    assert not result.drift_detected, result.summary()


def test_shifted_sessions_are_drift():
    result = compute_drift(_features(600, seed=1), simulate_drift(_features(600, seed=2)), threshold=0.3)
    assert result.drift_detected, result.summary()
    if result.columns["PageValues"].drifted is not None:  # per-column flags exist in the old format
        assert "PageValues" in result.drifted_columns()


def test_falls_back_to_scipy_when_evidently_cannot_run(monkeypatch):
    def broken(reference, current):
        raise ImportError("cannot import name 'infer_dtype_from_object'")

    monkeypatch.setattr(drift, "_run_evidently", broken)
    result = compute_drift(_features(600, seed=1), simulate_drift(_features(600, seed=2)), threshold=0.3)
    assert result.engine == "scipy"
    assert "infer_dtype_from_object" in result.note
    assert result.drift_detected


@pytest.mark.parametrize("n", [600, 1500])  # p-value tests up to 1,000 rows, distances above
def test_scipy_tests_flag_only_the_shifted_features(n):
    reference = prepare_frame(_features(n, seed=1))
    same = scipy_drift(reference, prepare_frame(_features(n, seed=2)))
    shifted = scipy_drift(reference, prepare_frame(simulate_drift(_features(n, seed=2))))
    assert sum(c.drifted for c in same.values()) <= 1
    for col in ["ProductRelated", "PageValues", "Month", "VisitorType"]:
        assert shifted[col].drifted, (col, shifted[col])
    assert shifted["Region"].drifted is False


def test_command_line_runs_from_the_repo_root(tmp_path):
    """`python src/drift.py` must find the shared schema in notebooks/ without PYTHONPATH."""
    reference, current = tmp_path / "reference.csv", tmp_path / "current.csv"
    _features(300, seed=1).to_csv(reference, index=False)
    simulate_drift(_features(300, seed=2)).to_csv(current, index=False)
    out = subprocess.run(
        [sys.executable, "src/drift.py", "--reference", str(reference), "--current", str(current)],
        cwd=ROOT, capture_output=True, text=True, timeout=120,
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.startswith("DRIFT"), out.stdout
