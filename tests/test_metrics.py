import math

import pytest

from trust.metrics import aggregate, classification_report, eer, roc_auc


def test_auc_perfect_random_and_ties():
    assert roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert roc_auc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == 0.0
    assert roc_auc([0, 1], [0.5, 0.5]) == 0.5
    # hand-checked example: 3 of the 4 positive/negative pairs ranked correctly
    assert roc_auc([0, 1, 0, 1], [0.1, 0.4, 0.5, 0.8]) == pytest.approx(0.75)
    assert math.isnan(roc_auc([1, 1], [0.2, 0.3]))


def test_eer():
    assert eer([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 0.0
    assert eer([0, 1, 0, 1], [0.1, 0.4, 0.5, 0.8]) == pytest.approx(0.5)


def test_classification_report_counts():
    r = classification_report([1, 1, 0, 0, 1], [0.9, 0.3, 0.2, 0.7, 0.6])
    assert r["confusion_matrix"] == {"tp": 2, "tn": 1, "fp": 1, "fn": 1}
    assert r["accuracy"] == pytest.approx(3 / 5)
    assert r["precision"] == pytest.approx(2 / 3)
    assert r["recall"] == pytest.approx(2 / 3)
    assert r["f1"] == pytest.approx(2 / 3)


def test_aggregate_methods():
    p = [0.1, 0.2, 0.9, 1.0]
    assert aggregate(p, "mean") == pytest.approx(0.55)
    assert aggregate(p, "median") == pytest.approx(0.55)
    assert aggregate(p, "top25") == pytest.approx(1.0)
    assert math.isnan(aggregate([]))
    with pytest.raises(ValueError):
        aggregate(p, "max")
