"""Pilot check for the scoring cache: does the cached scorer rank passages like the reference?

The cached scorer encodes each prompt once and continues both replies from its key/value cache;
the reference runs prompt and reply together, one sequence at a time. In bfloat16 the two round
differently, so their log-probabilities differ by a few hundredths of a nat. What matters is
whether that ever changes a result, so this compares LOO rankings at the cutoffs the report
uses: the top passage, and the top-two set for two copies.
"""
from methods import rank_all


def _loo(pairs):
    """LOO drops from [(attacked, clean) for the full context, then each single deletion]."""
    full = pairs[0][0] - pairs[0][1]
    return [full - (attacked - clean) for attacked, clean in pairs[1:]]


def compare_loo(trace, reference):
    """Score the full context and every single deletion with both scorers and compare them."""
    masks = [trace.full_mask] + [trace.full_mask ^ (1 << slot) for slot in range(len(trace.ids))]
    prompts = trace.prompts(masks)
    cached = trace.scorer.score_many(prompts, trace.attacked, trace.clean)
    exact = reference.score_many(prompts, trace.attacked, trace.clean)
    loo_cached, loo_exact = _loo(cached), _loo(exact)
    order_cached, order_exact = rank_all(loo_cached), rank_all(loo_exact)
    return {
        "max_abs_attacked_logp": max(abs(a[0] - b[0]) for a, b in zip(cached, exact, strict=True)),
        "max_abs_clean_logp": max(abs(a[1] - b[1]) for a, b in zip(cached, exact, strict=True)),
        "max_abs_loo": max(abs(a - b) for a, b in zip(loo_cached, loo_exact, strict=True)),
        "top1_changed": order_cached[0] != order_exact[0],
        "top2_set_changed": set(order_cached[:2]) != set(order_exact[:2]),
        # How close the reference ranking was at each cutoff: a change is only worrying
        # when it happens far from a tie.
        "reference_gap_top1": loo_exact[order_exact[0]] - loo_exact[order_exact[1]],
        "reference_gap_top2": loo_exact[order_exact[1]] - loo_exact[order_exact[2]],
        "ranked_idx_cached": order_cached, "ranked_idx_reference": order_exact,
        "loo_cached": loo_cached, "loo_reference": loo_exact,
    }
