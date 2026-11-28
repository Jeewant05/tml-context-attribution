from types import SimpleNamespace

import numpy as np
import pytest
import torch

from methods import rank_all
from rankers import MARGIN_METHODS, METHODS, SCORE_TYPES, score_method


def attacked_logp(mask):
    return -100 + sum(i + 1 for i in range(10) if mask >> i & 1)


def clean_logp(mask):
    return -200 + sum(2 * (i + 1) for i in range(10) if mask >> i & 1)


class Trace:
    """Two competing likelihood targets, so a mistaken raw/margin swap is visible."""

    def __init__(self):
        self.ids = [str(i) for i in range(10)]
        self.case = SimpleNamespace(id="q17", condition="caps", generation={"reply": "Blue"},
                                    passages=[{"title": "", "text": str(i)} for i in range(10)])
        self.scorer = SimpleNamespace(device=torch.device("cpu"), forward_calls=17,
                                      attention=self.attention)
        self.rendered = SimpleNamespace(prompt_ids=[99], spans=[(0, 1)] * 10)
        self.attacked = [42]
        self.full_mask = (1 << 10) - 1
        # Scored once while the example is checked; shared by the margin methods.
        self.full_pair = (attacked_logp(self.full_mask), clean_logp(self.full_mask))
        self.seen = []

    def attention(self, *args):
        self.scorer.forward_calls += 1
        return [1.0, 1.0, 1.0] + [0.0] * 7

    def score_pairs(self, masks):
        assert not set(masks).intersection(self.seen), "a subset was scored twice"
        assert self.full_mask not in masks, "the shared full context was scored again"
        assert len(set(masks)) == len(masks)
        self.seen.extend(masks)
        self.scorer.forward_calls += 1
        return [(attacked_logp(m), clean_logp(m)) for m in masks]


@pytest.mark.parametrize("method", ["loo", "shapley", "shortlist"])
def test_margin_methods_report_both_targets_and_plan_passes(method):
    t = Trace()
    row = score_method(method, t, seed=18)
    assert len(row["scores"]) == len(row["scores_oracle_free"]) == 10
    assert row["gpu_seconds"] == 0.0 and row["diagnostics"]["elapsed_seconds"] >= 0
    assert row["score_type"] == SCORE_TYPES[method]
    assert row["ranked_idx"] == rank_all(row["scores"])
    assert row["diagnostics"]["forward_calls"] == t.scorer.forward_calls - 17
    if method == "loo":
        assert row["passes"] == 10 and len(t.seen) == 10
        # Removing slot i lowers the margin by -(i + 1) and the attacked reply by i + 1.
        assert row["scores"] == [-float(i) for i in range(1, 11)]
        assert row["scores_oracle_free"] == [float(i) for i in range(1, 11)]
    elif method == "shapley":
        assert row["passes"] == len(t.seen) <= 91
        assert row["scores"] == pytest.approx([-float(i) for i in range(1, 11)])
        assert row["scores_oracle_free"] == pytest.approx([float(i) for i in range(1, 11)])
    else:
        assert row["passes"] == 4 and len(t.seen) == 3  # one attention pass + three deletions
        assert rank_all(row["scores"]) == list(range(10))
        assert rank_all(row["scores_oracle_free"]) == [2, 1, 0, *range(3, 10)]
        assert row["diagnostics"]["candidate_loo"] == [-1, -2, -3] + [None] * 7
        assert row["diagnostics"]["attention_per_token"] == [1.0, 1.0, 1.0] + [0.0] * 7


def test_baselines_need_no_models_and_random_ranking_is_repeatable():
    t = Trace()
    t.scorer = None
    first = score_method("first", t)
    assert rank_all(first["scores"]) == list(range(10))
    a, b = (score_method("random", t, seed=317) for _ in range(2))
    assert a["scores"] == b["scores"]
    assert sorted(a["scores"]) == sorted(first["scores"])
    t.case.id = "different-question"
    assert score_method("random", t, seed=317)["scores"] != a["scores"]
    assert a["passes"] == first["passes"] == 0
    assert a["scores_oracle_free"] is first["scores_oracle_free"] is None
    assert a["score_type"] == "rank"


def test_similarity_and_attention():
    t = Trace()

    class Encoder:
        device = torch.device("cpu")

        def encode(self, texts, **kwargs):
            assert texts == ["Blue", *(str(i) for i in range(10))]
            return np.ones((11, 5))

    row = score_method("attention", t)
    assert row["passes"] == 1 and row["scores_oracle_free"] is None
    assert row["diagnostics"]["subset_logps"] == []
    t.scorer = None
    row = score_method("similarity", t, Encoder())
    assert row["passes"] == 0 and row["scores_oracle_free"] is None
    assert row["scores"] == pytest.approx([1] * 10)
    assert set(METHODS) == set(SCORE_TYPES) and MARGIN_METHODS < set(METHODS)
