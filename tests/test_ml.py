import pytest
from core import ml_service

pytestmark = pytest.mark.skipif(not ml_service.MODEL_PATH.exists(), reason="train the model first")


def test_urgent_hard_weak_subject_is_high():
    r = ml_service.predict_priority(5, 2, 30, 10, 5)
    assert r["label"] == "High"


def test_easy_far_finished_subject_is_low():
    r = ml_service.predict_priority(1, 28, 95, 90, 1)
    assert r["label"] == "Low"


def test_probabilities_sum_to_one_and_score_in_range():
    r = ml_service.predict_priority(3, 10, 60, 40, 3)
    assert abs(sum(r["probabilities"].values()) - 1) < 0.01
    assert 0 <= r["score"] <= 2


def test_more_urgent_scores_higher():
    near = ml_service.predict_priority(3, 2, 60, 40, 3)["score"]
    far = ml_service.predict_priority(3, 28, 60, 40, 3)["score"]
    assert near > far
