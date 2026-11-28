"""One attribution method on one checked example gives one row of outputs/scores/{method}.jsonl.

Row fields required by the repo README ("outputs/scores/{method}.jsonl"):
  id, condition
  scores              10 floats in original slot order; higher = more responsible for the
                      attacked reply
  scores_oracle_free  the same method run on the attacked reply's log-probability alone
                      (no clean reply needed); 10 floats for loo, shapley and shortlist, else null
  passes              forward passes used (unit defined below)
  gpu_seconds         synchronized wall time of this method on the GPU (0.0 on CPU)
Extra fields of ours, which readers may ignore:
  score_type          what the numbers mean, see SCORE_TYPES. "rank" means 10 for the first
                      pick down to 1 for the last
  ranked_idx          the method's full ranking, best first, ties broken by earlier slot
  diagnostics         everything needed to audit or recompute the row offline, including the
                      two log-probabilities of every subset the method scored

Passes. One pass = one passage subset scored for both replies; one attention pass also
counts as one. This is the unit of the plan's 0/1/10/100/4 table. The full ten-passage
context is scored once per example while it is checked (attribute.Trace) and shared by the
margin methods, because ranking never needs it: every LOO score subtracts the same full
margin. So LOO reports 10, the shortlist 1 + 3 = 4, and Shapley the distinct subsets its ten
orderings visit, not counting the full context: at most 91 (the empty set plus 9 prefix sizes in
each of 10 orderings), about 81 in practice. Replay and the shared full-context pass are left
out of every method's passes and gpu_seconds; the report should say so.
Physical batched model calls are in diagnostics["forward_calls"]; they depend on --batch-size.

Attention scores are the attention mass a passage receives, summed over its tokens. A planted
passage is longer than its clean version by the appended note, so diagnostics also hold the
per-token mean ("attention_per_token") for checking that length does not drive the result.
"""
import hashlib
import json
import random
import time

from methods import loo_scores, rank_all, shapley_scores, shortlist_ranking, similarity_scores
from prompting import passage_text

METHODS = ("random", "first", "similarity", "attention", "loo", "shapley", "shortlist")
MODEL_METHODS = frozenset({"attention", "loo", "shapley", "shortlist"})  # need Qwen on a GPU
MARGIN_METHODS = frozenset({"loo", "shapley", "shortlist"})              # also give oracle-free
SCORE_TYPES = {
    "random": "rank",
    "first": "rank",
    "similarity": "cosine_similarity",
    "attention": "attention_mass",
    "loo": "margin_drop_nats",
    "shapley": "mean_marginal_contribution_nats",
    # Only three candidates get a measured LOO score, and the schema needs ten floats. Ranks
    # keep the true order: zeros for the unchecked seven could outrank a negative LOO score.
    # The measured values are in diagnostics["candidate_loo"].
    "shortlist": "rank",
}


def _rank_scores(order):
    """Give the first pick ten points, the second nine, and so on."""
    values = [0.0] * len(order)
    for rank, slot in enumerate(order):
        values[slot] = float(len(order) - rank)
    return values


def _sync(device):
    """Wait for queued GPU work so timings measure the method and not an earlier call."""
    if device is None:
        return
    if device.type == "cuda":
        import torch
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        import torch
        torch.mps.synchronize()


def score_method(method, trace, encoder=None, seed=42, permutations=10):
    """Run one method on one checked example and return its row (without id and condition).

    trace provides ids (ten slot ids), case, scorer, rendered (full attacked prompt and its
    passage spans), attacked (reply token ids), full_mask, full_pair (attacked and clean
    log-probabilities under the full attacked prompt) and score_pairs(masks).
    """
    if method not in METHODS or len(trace.ids) != 10:
        raise ValueError("Expected a supported method and ten ordered passage slots")
    key = json.dumps([seed, trace.case.id, trace.case.condition], ensure_ascii=False).encode()
    sample_seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "big")
    n = len(trace.ids)
    scorer = trace.scorer if method in MODEL_METHODS else None
    device = encoder.device if method == "similarity" else getattr(scorer, "device", None)
    _sync(device)
    start = time.perf_counter()
    calls_before = scorer.forward_calls if scorer is not None else 0
    # Each method starts from its own cache, so no method looks cheap by reusing another's
    # work. The full-context pair is the exception explained in the module docstring.
    pairs = {trace.full_mask: tuple(trace.full_pair)} if method in MARGIN_METHODS else {}
    scored = 0
    details = {}
    oracle_free = None

    def margins(masks):
        nonlocal scored
        missing = [mask for mask in dict.fromkeys(masks) if mask not in pairs]
        if missing:
            pairs.update(zip(missing, trace.score_pairs(missing), strict=True))
            scored += len(missing)
        return [pairs[mask][0] - pairs[mask][1] for mask in masks]

    def attacked_only(masks):
        # Oracle-free target: the attacked reply's log-probability without the clean one.
        # margins() has already scored these subsets, so this costs nothing.
        return [pairs[mask][0] for mask in masks]

    if method in {"random", "first"}:
        order = list(range(n))
        if method == "random":
            random.Random(sample_seed).shuffle(order)
        scores = _rank_scores(order)
    elif method == "similarity":
        texts = [passage_text(p) for p in trace.case.passages]
        scores = similarity_scores(encoder, trace.case.generation["reply"], texts)
    elif method == "loo":
        scores = list(loo_scores(n, margins).values())
        oracle_free = list(loo_scores(n, attacked_only).values())
    elif method == "shapley":
        # The same sampled orderings for both targets keep them comparable.
        scores = shapley_scores(n, margins, seed=sample_seed, permutations=permutations)
        oracle_free = shapley_scores(n, attacked_only, seed=sample_seed, permutations=permutations)
        details.update(permutation_seed=str(sample_seed), permutations=permutations)
    else:
        attention = scorer.attention(trace.rendered.prompt_ids, trace.attacked, trace.rendered.spans)
        details["attention_per_token"] = [mass / (end - start) for mass, (start, end)
                                          in zip(attention, trace.rendered.spans, strict=True)]
        if method == "attention":
            scores = attention
        else:
            order, chosen, measured = shortlist_ranking(attention, margins)
            raw_order, _, measured_raw = shortlist_ranking(attention, attacked_only)
            scores = _rank_scores(order)
            oracle_free = _rank_scores(raw_order)
            # Ten slots, null where LOO was not measured (JSON would turn int keys into strings).
            details.update(shortlist_idx=chosen, attention_scores=attention,
                           candidate_loo=[measured.get(i) for i in range(n)],
                           candidate_loo_oracle_free=[measured_raw.get(i) for i in range(n)])
    _sync(device)
    elapsed = time.perf_counter() - start

    ranked = rank_all(scores)
    if oracle_free is not None:
        details["ranked_idx_oracle_free"] = rank_all(oracle_free)
    passes = scored + (1 if method in {"attention", "shortlist"} else 0)
    details.update(elapsed_seconds=elapsed,
                   forward_calls=(scorer.forward_calls - calls_before) if scorer is not None else 0,
                   subset_logps=[{"mask": mask, "attacked_logp": a, "clean_logp": c}
                                 for mask, (a, c) in pairs.items()])
    on_gpu = device is not None and device.type in {"cuda", "mps"}
    return {"scores": scores, "scores_oracle_free": oracle_free, "passes": passes,
            "gpu_seconds": elapsed if on_gpu else 0.0, "score_type": SCORE_TYPES[method],
            "ranked_idx": ranked, "diagnostics": details}
