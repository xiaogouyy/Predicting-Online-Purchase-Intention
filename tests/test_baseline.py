"""Model vs. baseline: the final model must beat a naive prediction before it can be registered."""
import pytest
from conftest import make_sessions
from sklearn.metrics import average_precision_score

from train_mlflow import build_model, check_beats_baseline


def test_stacking_beats_the_purchase_rate_baseline_on_unseen_sessions():
    # fit on one synthetic sample, score on new sessions that the models have not seen
    train = make_sessions(n=400, seed=1)
    test = make_sessions(n=200, seed=2)
    X_train, y_train = train.drop(columns="Revenue"), train["Revenue"]
    X_test, y_test = test.drop(columns="Revenue"), test["Revenue"]

    ap = {}
    for name in ["baseline", "stacking"]:
        model = build_model(name, quick=True).fit(X_train, y_train)
        ap[name] = average_precision_score(y_test, model.predict_proba(X_test)[:, 1])

    # the same probability for every session ranks nobody first, so AP = share of buyers
    assert ap["baseline"] == pytest.approx(y_test.mean())
    assert ap["stacking"] > ap["baseline"] + 0.2
    check_beats_baseline(ap["stacking"], ap["baseline"])


@pytest.mark.parametrize("model_ap", [0.10, 0.156])
def test_model_that_does_not_beat_the_baseline_is_rejected(model_ap):
    with pytest.raises(ValueError, match="does not beat the baseline"):
        check_beats_baseline(model_ap, 0.156)
