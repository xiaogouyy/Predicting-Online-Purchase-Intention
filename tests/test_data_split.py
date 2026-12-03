"""Unit tests for the data split, validation and model-input preparation (component B).

Runs on synthetic sessions, so CI never needs the UCI download.
"""
import pandas as pd
import pytest
from conftest import make_sessions

from data_validation import create_splits, validate_data
from preprocessing import load_split, prepare_features
from schema import FEATURE_COLUMNS, SchemaError


@pytest.fixture
def raw_with_duplicates():
    """500 unique sessions (Revenue as bool, like the UCI file) plus 10 exact duplicates."""
    raw = make_sessions(n=500, seed=1)
    raw["Revenue"] = raw["Revenue"].astype(bool)
    return pd.concat([raw, raw.iloc[[3, 50, 51, 120, 200, 201, 300, 333, 400, 499]]], ignore_index=True)


def test_validate_data_accepts_raw_file_and_rejects_bad_rows(raw_with_duplicates):
    validate_data(raw_with_duplicates)
    bad = raw_with_duplicates.copy()
    bad.loc[0, "SpecialDay"] = 3.0
    with pytest.raises(ValueError, match="SpecialDay"):
        validate_data(bad)
    with pytest.raises(ValueError, match="both purchase classes"):
        validate_data(raw_with_duplicates.assign(Revenue=False))


def test_split_is_deduplicated_stratified_disjoint_and_reproducible(raw_with_duplicates, tmp_path):
    train, test = create_splits(raw_with_duplicates, output_dir=tmp_path / "a")

    # duplicates removed, nothing lost, 80/20
    assert len(train) + len(test) == 500
    assert len(test) == 100
    assert train.index.intersection(test.index).empty
    # stratified: the purchase rate is the same in both parts (within one session)
    assert abs(train["Revenue"].mean() - test["Revenue"].mean()) < 0.01
    # files for training, auditing and the manifest are written
    written = {p.name for p in (tmp_path / "a").iterdir()}
    assert written == {"train_raw.csv", "test_raw.csv", "removed_exact_duplicates.csv", "split_manifest.csv"}
    assert len(pd.read_csv(tmp_path / "a" / "removed_exact_duplicates.csv")) == 10

    # same input -> byte-identical split
    create_splits(raw_with_duplicates, output_dir=tmp_path / "b")
    for name in ["split_manifest.csv", "train_raw.csv", "test_raw.csv"]:
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()


def test_split_files_load_as_model_input(raw_with_duplicates, tmp_path):
    create_splits(raw_with_duplicates, output_dir=tmp_path)
    X, y = load_split(tmp_path / "train_raw.csv")
    assert list(X.columns) == FEATURE_COLUMNS  # source_row_id and Revenue removed
    assert len(X) == len(y) == 400
    assert set(y) == {0, 1}


def test_training_split_with_a_missing_target_is_rejected(raw_with_duplicates, tmp_path):
    train, _ = create_splits(raw_with_duplicates, output_dir=tmp_path)
    broken = train.reset_index()
    broken["Revenue"] = broken["Revenue"].astype(float)
    broken.loc[0, "Revenue"] = float("nan")
    broken.to_csv(tmp_path / "broken.csv", index=False)
    with pytest.raises(SchemaError, match="Revenue"):
        load_split(tmp_path / "broken.csv")


@pytest.mark.parametrize("bad_value", [0.5, 2, -1])
def test_training_split_with_a_non_binary_target_is_rejected(raw_with_duplicates, tmp_path, bad_value):
    """A target like 0.5 must not be silently cast to 0 (review comment on #26)."""
    train, _ = create_splits(raw_with_duplicates, output_dir=tmp_path)
    broken = train.reset_index()
    broken["Revenue"] = broken["Revenue"].astype(float)
    broken.loc[0, "Revenue"] = bad_value
    broken.to_csv(tmp_path / "broken.csv", index=False)
    with pytest.raises(SchemaError, match="Revenue"):
        load_split(tmp_path / "broken.csv")


def test_prepare_features_handles_text_input_like_a_web_form(sessions):
    """The frontend / simulator may send everything as strings and in any column order."""
    as_text = sessions.drop(columns="Revenue").head(5).astype(str).iloc[:, ::-1]
    as_text["Weekend"] = ["TRUE", "false", "1", "0", "True"]
    X = prepare_features(as_text)
    assert list(X.columns) == FEATURE_COLUMNS
    assert X["Weekend"].tolist() == [True, False, True, False, True]
    assert X["Browser"].dtype == "int64"
    pd.testing.assert_series_equal(X["PageValues"], sessions["PageValues"].head(5), check_exact=False)


def test_prepare_features_rejects_what_it_cannot_fix(sessions):
    bad = sessions.drop(columns=["Revenue", "Region"]).head(5).astype({"Weekend": str})
    bad["Weekend"] = "maybe"
    with pytest.raises(SchemaError) as info:
        prepare_features(bad)
    assert any("Region" in e for e in info.value.errors)
    assert any("Weekend" in e for e in info.value.errors)
