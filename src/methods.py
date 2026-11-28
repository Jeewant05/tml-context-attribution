"""Passage attribution methods for fixed, observed replies.

Bit i in a subset mask represents slot i in the original passage order. A margin function
takes a list of masks and returns one number per mask, in order. rankers.py passes either the
attack margin (attacked minus clean log-probability) or the attacked log-probability alone.
None of the methods sees source labels, and all of them can be tested with a fake margin
function, without a model.
"""

from collections.abc import Callable, Iterable, Sequence
import math
import random


MarginFunction = Callable[[list[int]], Sequence[float]]
SHORTLIST_SIZE = 3  # the plan's "attention picks 3 candidates; LOO checks only those"


def _subset_scores(margins: MarginFunction, masks: Iterable[int]) -> dict[int, float]:
    unique_masks = list(dict.fromkeys(masks))
    values = dict(zip(unique_masks, map(float, margins(unique_masks)), strict=True))
    if not all(math.isfinite(value) for value in values.values()):
        raise ValueError("Every requested subset must have a finite margin")
    return values


def rank_all(scores: Sequence[float]) -> list[int]:
    """Rank passages by score, with earlier original slots first on a tie.

    analyze_two_copy.order() uses the same rule, so a ranking written to a score file and one
    recomputed from its scores agree. Exact ties are rare for continuous scores; examples whose
    clean and attacked replies are identical (all margins zero) are skipped before scoring.
    """
    if not all(math.isfinite(value) for value in scores):
        raise ValueError("Passage scores must be finite")
    return sorted(range(len(scores)), key=lambda i: (-scores[i], i))


def loo_scores(
    n: int, margins: MarginFunction, candidates: Sequence[int] | None = None
) -> dict[int, float]:
    """Compute the signed drop from the full margin for each requested slot."""
    if n < 1:
        raise ValueError("At least one passage is required")
    slots = list(range(n) if candidates is None else candidates)
    if len(set(slots)) != len(slots) or any(i < 0 or i >= n for i in slots):
        raise ValueError("Candidates must be distinct original passage slots")
    if not slots:
        return {}
    full = (1 << n) - 1
    removals = {i: full ^ (1 << i) for i in slots}
    values = _subset_scores(margins, [full, *removals.values()])
    return {i: values[full] - values[mask] for i, mask in removals.items()}


def shapley_scores(
    n: int, margins: MarginFunction, *, seed: int, permutations: int = 10
) -> list[float]:
    """Average each slot's incremental contribution over seeded random orders.

    Sampling is with replacement. Submit each distinct prefix as one mask, so
    the scorer can microbatch prompts and render passages in original order.
    """
    if n < 1 or permutations < 1:
        raise ValueError("At least one passage and one permutation are required")
    rng = random.Random(seed)
    steps = []
    for _ in range(permutations):
        mask = 0
        for slot in rng.sample(range(n), n):
            expanded = mask | (1 << slot)
            steps.append((slot, mask, expanded))
            mask = expanded

    values = _subset_scores(margins, [0, *(after for _, _, after in steps)])
    totals = [0.0] * n
    for slot, before, after in steps:
        totals[slot] += values[after] - values[before]
    return [value / permutations for value in totals]


def similarity_scores(encoder, reply: str, passage_texts: Sequence[str]) -> list[float]:
    """Return cosine similarities from one encoder call for reply and passages."""
    import numpy as np

    if not passage_texts:
        raise ValueError("At least one passage is required")
    embeddings = np.asarray(
        encoder.encode([reply, *passage_texts], convert_to_numpy=True, show_progress_bar=False),
        dtype=np.float64,
    )
    if embeddings.ndim != 2 or embeddings.shape[0] != len(passage_texts) + 1:
        raise ValueError("Encoder must return one embedding per input")
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    if not np.all(np.isfinite(norms) & (norms > 0)):
        raise ValueError("Cosine similarity requires finite, nonzero embeddings")
    normalized = embeddings / norms
    return (normalized[1:] @ normalized[0]).tolist()


def shortlist_ranking(
    attention_scores: Sequence[float], margins: MarginFunction
) -> tuple[list[int], list[int], dict[int, float]]:
    """Rerank attention's top three by LOO and keep the other seven in attention order.

    Returns (ranking, candidates in attention order, {candidate slot: LOO score}). The method
    can never do better than attention's top-3 recall, which analyze_two_copy.py reports.
    """
    attention_order = rank_all(attention_scores)
    candidates = attention_order[:SHORTLIST_SIZE]
    checked = loo_scores(len(attention_scores), margins, candidates)
    reranked = sorted(candidates, key=lambda i: (-checked[i], i))
    return reranked + attention_order[SHORTLIST_SIZE:], candidates, checked
