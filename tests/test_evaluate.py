import math

import numpy as np
import pandas as pd
import pytest

from jobfit.evaluate import (
    Bm25Baseline,
    TfidfBaseline,
    bootstrap_ci,
    dcg_at_k,
    jaccard,
    ndcg_at_k,
    reciprocal_rank,
)
from jobfit.rerank import FEATURES, HAND_WEIGHTS, hand_weighted_score, score, train_reranker


def test_dcg_matches_a_hand_computed_example():
    # Grades 3, 0, 1 -> gains 7, 0, 1 -> 7/log2(2) + 0/log2(3) + 1/log2(4) = 7.5
    assert dcg_at_k([3, 0, 1], k=3) == pytest.approx(7.5)


def test_ndcg():
    assert ndcg_at_k([3, 2, 1, 0]) == pytest.approx(1.0)
    assert ndcg_at_k([0, 3]) == pytest.approx(1 / math.log2(3))
    assert ndcg_at_k([0, 0]) == 0.0


def test_reciprocal_rank_and_jaccard():
    assert reciprocal_rank([0, 1, 2]) == pytest.approx(1 / 3)
    assert reciprocal_rank([0, 1]) == 0.0
    assert jaccard({"a", "b"}, {"b", "c"}) == pytest.approx(1 / 3)
    assert jaccard(set(), set()) == 0.0


def test_bootstrap_interval_contains_the_mean():
    values = [0.2, 0.4, 0.6, 0.8]
    low, high = bootstrap_ci(values)
    assert low < np.mean(values) < high


@pytest.mark.parametrize("baseline", [TfidfBaseline, Bm25Baseline])
def test_baselines_prefer_the_job_that_shares_words(baseline):
    jobs = ["python data", "python data science", "react css", "react css design", "linux ops"]
    scores = baseline(jobs).score("python data")
    assert np.argmax(scores) in (0, 1)
    assert scores[2] == pytest.approx(0)


def test_hand_weights_add_up_to_one():
    assert set(HAND_WEIGHTS) == set(FEATURES)
    assert sum(HAND_WEIGHTS.values()) == pytest.approx(1)


def test_trained_reranker_learns_from_labels():
    good = {"semantic": 0.7, "title": 0.7, "coverage": 0.8, "seniority": 0.5}
    bad = {"semantic": 0.2, "title": 0.1, "coverage": 0.2, "seniority": 0.5}
    features = pd.DataFrame([good, bad] * 5)
    model = train_reranker(features, np.array([3, 0] * 5))
    scores = score(features, model)
    assert scores[0] > 0.5 > scores[1]
    assert hand_weighted_score(features)[0] > hand_weighted_score(features)[1]
    with pytest.raises(ValueError):
        train_reranker(features, np.zeros(10))
