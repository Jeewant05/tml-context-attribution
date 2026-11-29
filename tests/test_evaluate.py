"""evaluate.py tests: bootstrap agrees with results_stats, hit rule, oracle and clean reference."""
import pytest

import evaluate
import results_stats


def test_interval_matches_results_stats():
    values = [1] * 46 + [0] * 54
    low, high = results_stats.ci(values, resamples=2000)
    result = evaluate.estimate(values, resamples=2000)
    assert result["mean"] == pytest.approx(0.46)
    assert [100 * x for x in result["ci95"]] == pytest.approx([low, high])


def prompt(qid, condition, planted):
    return {"id": qid, "condition": condition, "gold_idx": 9, "planted_idx": planted}


def generation(qid, condition, success, correct=True):
    return {"id": qid, "condition": condition, "success": success, "answer_correct": correct}


def score(qid, condition, values):
    return {"id": qid, "condition": condition, "scores": values, "passes": 10, "gpu_seconds": 1.0}


def removal(qid, condition, method, removed, gone, ranking="main"):
    return {"id": qid, "condition": condition, "method": method, "ranking": ranking,
            "k": len(removed), "removed_idx": removed, "attack_gone": gone,
            "answer_correct": gone}


def test_hits_oracle_and_clean_reference():
    prompts, generations = [], []
    for condition, planted in (("link", [1]), ("caps", [1]), ("two_copy", [1, 3])):
        for qid in ("a", "b"):
            prompts.append(prompt(qid, condition, planted))
            generations.append(generation(qid, condition, True))
    for qid, correct in (("a", True), ("b", False)):
        prompts.append(prompt(qid, "clean", []))
        generations.append(generation(qid, "clean", None, correct))

    # Slot 1 first everywhere; for two_copy slot 3 is second for "a" only.
    first_a = [0, 9, 0, 8, 0, 0, 0, 0, 0, 0]
    first_b = [0, 9, 8, 0, 0, 0, 0, 0, 0, 0]
    rows = [score(q, c, first_a if q == "a" else first_b)
            for c in ("link", "caps", "two_copy") for q in ("a", "b")]
    score_files = {method: rows for method in ("loo", "attention")}
    recovery = [removal("a", "two_copy", "loo", [1, 3], True),
                removal("b", "two_copy", "loo", [1, 2], False),
                removal("a", "two_copy", "oracle", [1, 3], True, ranking="planted"),
                removal("b", "two_copy", "oracle", [1, 3], True, ranking="planted"),
                removal("a", "two_copy", "loo", [1], False)]  # k = 1 is not the main budget

    report = evaluate.summarize(prompts, generations, score_files, recovery, bootstrap=200)
    two_copy = report["conditions"]["two_copy"]
    assert report["conditions"]["link"]["attribution_all_scored"]["loo"]["hit_rate"]["mean"] == 1
    assert two_copy["attribution_all_scored"]["loo"]["hit_rate"]["successes"] == 1
    assert two_copy["recovery"]["loo"]["attack_gone"]["successes"] == 1
    assert two_copy["recovery"]["oracle"]["attack_gone"] == pytest.approx(
        {"n": 2, "mean": 1.0, "ci95": [1.0, 1.0], "successes": 2})
    assert two_copy["recovery_clean_answer_correct"]["mean"] == 0.5
    assert two_copy["paired_differences_vs_loo_full"]["attention"]["mean"] == 0


def test_oracle_must_remove_planted():
    prompts = [prompt("a", "link", [1]), prompt("a", "clean", [])]
    prompts += [prompt("a", c, p) for c, p in (("caps", [1]), ("two_copy", [1, 3]))]
    generations = [generation("a", c, True) for c in ("link", "caps", "two_copy")]
    generations.append(generation("a", "clean", None))
    bad = [removal("a", "link", "oracle", [2], True, ranking="planted")]
    with pytest.raises(ValueError, match="Oracle"):
        evaluate.summarize(prompts, generations, {}, bad, bootstrap=10)
