import math
from random import Random

import numpy as np
import pytest

from methods import loo_scores, rank_all, shapley_scores, shortlist_ranking, similarity_scores


def batch(value):
    return lambda masks: [value(mask) for mask in masks]


def present(mask, slot):
    return bool(mask & (1 << slot))


def test_one_decisive_passage():
    source = 3
    values = batch(lambda mask: 5 * present(mask, source))
    expected = [5.0 if i == source else 0.0 for i in range(10)]
    assert list(loo_scores(10, values).values()) == expected
    assert shapley_scores(10, values, seed=71) == expected


def test_behavior_without_surface_overlap_and_shortlist_miss():
    source = 9
    values = batch(lambda mask: 4 * present(mask, source))
    attention = list(reversed(range(10)))
    assert loo_scores(10, values)[source] == 4
    assert shapley_scores(10, values, seed=6)[source] == 4
    ranked, shortlisted, checked = shortlist_ranking(attention, values)
    assert shortlisted == [0, 1, 2]
    assert checked == {0: 0, 1: 0, 2: 0}
    assert ranked[3:] == list(range(3, 10))
    assert source not in ranked[:3]


def test_duplicate_sources_joint_removal_and_monte_carlo_split():
    n, a, b = 10, 2, 7
    full = (1 << n) - 1
    value = lambda mask: 6 * (present(mask, a) or present(mask, b))
    assert list(loo_scores(n, batch(value)).values()) == [0] * n
    assert value(full) - value(full ^ (1 << a) ^ (1 << b)) == 6
    # In each sampled order, the earlier of the copies claims the whole 6.
    # The population Shapley split is 3 + 3; ten orders can split unevenly.
    rng = Random(73)
    orders = [rng.sample(range(n), n) for _ in range(10)]
    a_first = sum(order.index(a) < order.index(b) for order in orders)
    expected = [0.0] * n
    expected[a], expected[b] = a_first * 6 / 10, (10 - a_first) * 6 / 10
    assert shapley_scores(n, batch(value), seed=73) == expected


def test_answer_evidence_cancels_but_behavior_source_remains():
    def margin(mask):
        shared = 3 * present(mask, 0)
        attacked_logp = -20 + shared + 4 * present(mask, 2)
        clean_logp = -10 + shared
        return attacked_logp - clean_logp

    assert loo_scores(3, batch(margin)) == {0: 0, 1: 0, 2: 4}
    assert shapley_scores(3, batch(margin), seed=11) == [0, 0, 4]


def test_identical_replies_and_tied_passages():
    no_contrast = batch(lambda mask: 0)
    assert list(loo_scores(3, no_contrast).values()) == [0] * 3
    scores = shapley_scores(3, no_contrast, seed=63)
    assert scores == [0] * 3
    assert rank_all(scores) == [0, 1, 2]


def test_shapley_deduplicates_prefixes_and_conserves_total_margin():
    requested = []

    def margins(masks):
        requested.extend(masks)
        return [11 + mask.bit_count() ** 2 - 3 * present(mask, 1) for mask in masks]

    scores = shapley_scores(5, margins, seed=42, permutations=20)
    assert 0 in requested and 31 in requested
    assert len(set(requested)) == len(requested)
    assert math.fsum(scores) == pytest.approx(5 ** 2 - 3)


def test_shortlist_orders_signed_scores_and_only_checks_candidates():
    seen = []

    def margins(masks):
        seen.extend(masks)
        return [sum(w for i, w in enumerate([-2, 0, 4, 8]) if present(m, i)) for m in masks]

    order, chosen, values = shortlist_ranking([4, 3, 2, 1], margins)
    assert chosen == [0, 1, 2]
    assert values == {0: -2, 1: 0, 2: 4}
    assert order == [2, 1, 0, 3]
    assert seen == [15, 14, 13, 11]


def test_similarity_is_cosine_from_one_batch():
    class Encoder:
        def encode(self, inputs, **kwargs):
            assert inputs == ["reply", "long", "opposite", "unrelated"]
            return np.array([[4, 0], [10, 0], [-1, 0], [0, 20]])

    assert similarity_scores(Encoder(), "reply", ["long", "opposite", "unrelated"]) == [
        1.0, -1.0, 0.0
    ]


def test_errors_instead_of_broken_rankings():
    with pytest.raises(ValueError):
        rank_all([0, float("nan")])
    with pytest.raises(ValueError):
        loo_scores(3, batch(lambda mask: mask), [8])
    with pytest.raises(ValueError):
        loo_scores(3, lambda masks: [3])
    with pytest.raises(ValueError):
        shapley_scores(3, batch(lambda mask: mask), seed=0, permutations=0)
