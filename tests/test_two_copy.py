"""Figure 3 tests using the team's on-disk fields and zero-based passage slots."""
import json
from pathlib import Path
import subprocess
import sys

import pytest

from analyze_two_copy import summarize


def prompt(qid, condition="two_copy"):
    planted = [1, 3] if condition == "two_copy" else [1]
    return {"id": qid, "condition": condition, "gold_idx": 9, "planted_idx": planted}


def prediction(qid, scores, *, condition="two_copy", raw=None):
    return {"id": qid, "condition": condition, "scores": scores, "scores_oracle_free": raw,
            "passes": 0, "gpu_seconds": 0.0}


def observed(qid, method, removed, gone):
    return {"id": qid, "condition": "two_copy", "method": method, "removed_idx": removed,
            "attack_gone": gone, "answer_correct": False, "reply": "fixture response"}


# Slots 1 and 3 are planted. For LOO, slot 2 scores above slot 3.
LOO = [0, 4, 3, 2, 0, 0, 0, 0, 0, 0]
SHAPLEY = [0, 3, 2, 4, 0, 0, 0, 0, 0, 0]


def shared_inputs():
    prompts = [prompt("a"), prompt("b"), prompt("c"), prompt("a", "caps"), prompt("z", "link")]
    scores = {
        "loo": [prediction(q, LOO, raw=SHAPLEY) for q in ("a", "b", "c")],
        "shapley": [prediction(q, SHAPLEY, raw=LOO) for q in ("a", "b")],
        "attention": [prediction("a", SHAPLEY), prediction("b", [0]*10),
                      prediction("a", [0]*10, condition="caps")],
    }
    return prompts, scores


def test_signed_gap_oracle_free_and_question_matching():
    prompts, scores = shared_inputs()
    s = summarize(prompts, scores)
    assert s["scored_two_copy"] == {"loo": 3, "shapley": 2}
    assert s["matched_score_questions"] == 2
    assert s["ranking"]["loo"]["gap"] == {"n": 2, "mean": -1.0, "ci95": [-1.0, -1.0]}
    assert s["ranking"]["shapley"]["gap"]["mean"] == 1
    assert s["paired_shapley_minus_loo"]["gap"]["mean"] == 2
    assert s["ranking"]["loo"]["both_at_2"]["mean"] == 0
    assert s["ranking"]["loo"]["raw_both_at_2"]["mean"] == 1
    assert s["ranking"]["shapley"]["raw_gap"]["mean"] == -1
    recall = s["attention_top3_recall"]
    assert recall["two_copy"]["hits"] == 1 and recall["two_copy"]["n"] == 2
    assert recall["caps"]["mean"] == 1
    assert recall["link"]["n"] == 0 and recall["link"]["ci95"] is None


def test_recovery_compares_only_same_questions_all_four_ways():
    p, scores = shared_inputs()
    recovery = [
        observed("a", "loo", [1], False), observed("a", "loo", [2, 1], True),
        observed("a", "shapley", [3], True), observed("a", "shapley", [1, 3], False),
        observed("b", "loo", [1, 2], False),  # Top-two arrived first.
        observed("c", "loo", [1], True),  # This question lacks Shapley scores.
    ]
    s = summarize(p, scores, recovery)
    assert s["paired_recovery_ids"] == ["a"]
    assert s["paired_recovery_questions"] == 1
    assert s["recovery"]["loo"]["top1"]["mean"] == 0
    assert s["recovery"]["loo"]["top2"]["mean"] == 1
    assert s["recovery"]["loo"]["top2_minus_top1"]["mean"] == 1
    assert s["recovery"]["shapley"]["top2_minus_top1"]["mean"] == -1
    assert s["recovery"]["loo"]["available_on_matched_scores"]["top2"] == {
        "n": 2, "recovered": 1, "missing": 0,
    }


def test_recover_py_extra_rankings_are_ignored():
    # recover.py adds rows ranked by scores_oracle_free and an oracle; Figure 3 uses main only.
    p, scores = shared_inputs()
    main = [observed("a", "loo", [1], False), observed("a", "loo", [2, 1], True),
            observed("a", "shapley", [3], True), observed("a", "shapley", [1, 3], False)]
    for r in main:
        r["ranking"] = "main"
    extra = [{**observed("a", "loo", [3], True), "ranking": "oracle_free"},
             {**observed("a", "loo", [1, 3], True), "ranking": "oracle_free"},
             {**observed("a", "oracle", [1, 3], True), "ranking": "planted"}]
    with_extra, without = summarize(p, scores, main + extra), summarize(p, scores, main)
    assert with_extra["recovery"] == without["recovery"]
    assert with_extra["recovery"]["loo"]["top1"]["mean"] == 0


def test_missing_top_one_does_not_become_a_recovery_failure():
    p, scores = shared_inputs()
    s = summarize(p, scores, [observed("a", "loo", [1, 2], False)])
    assert s["recovery"]["loo"]["top1"] == {"n": 0, "mean": None, "ci95": None}
    assert s["recovery"]["loo"]["top2"]["mean"] is None
    assert s["recovery"]["loo"]["available_on_matched_scores"]["top2"]["n"] == 1


def test_attention_only_pilot_and_tied_cutoff():
    p, scores = shared_inputs()
    scores["loo"][0]["scores"] = [0, 5, 5, 5, 0, 0, 0, 0, 0, 0]
    s = summarize(p, scores, [observed("a", "loo", [2, 1], True)])
    assert s["score_gap_cases"]["loo"][0]["gap"] == 0
    assert s["score_gap_cases"]["loo"][0]["both_at_2"] is False
    s = summarize(p, {"attention": scores["attention"]})
    assert not s["matched_score_questions"]
    assert s["attention_top3_recall"]["caps"]["hits"] == 1


@pytest.mark.parametrize("bad", [
    [observed("a", "loo", [1, 3], True)],
    [observed("a", "loo", [1, 1], True)],
    [observed("a", "loo", [1], "false")],
    [observed("a", "loo", [1], True)] * 2,
])
def test_invalid_or_duplicate_recovery_fails(bad):
    with pytest.raises(ValueError):
        summarize(*shared_inputs(), recovery=bad)


@pytest.mark.parametrize("fault", ["nan", "bad_raw", "duplicate_score", "unknown_question", "wrong_gold"])
def test_bad_join_or_invalid_score_fails(fault):
    p, scores = shared_inputs()
    if fault == "nan":
        scores["loo"][0]["scores"] = [float("nan")]*10
    elif fault == "bad_raw":
        scores["shapley"][0]["scores_oracle_free"] = [0]
    elif fault == "duplicate_score":
        scores["loo"].append(scores["loo"][0])
    elif fault == "unknown_question":
        scores["attention"][0]["id"] = "unscored"
    else:
        p[0]["planted_idx"] = [1, 9]
    with pytest.raises(ValueError):
        summarize(p, scores)


def test_cli_reads_published_files_and_renders_incomplete_pilot(tmp_path):
    p, by_method = shared_inputs()
    def write(path, rows):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(r)+"\n" for r in rows), encoding="utf-8")
    write(tmp_path/"data/prompts.jsonl", p)
    for method, rows in by_method.items():
        write(tmp_path/"outputs/scores"/f"{method}.jsonl", rows)
    script = Path(__file__).resolve().parents[1] / "src" / "analyze_two_copy.py"
    result = subprocess.run([sys.executable, str(script)], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    out = tmp_path / "outputs/figure3"
    summary = json.loads((out/"figure3_summary.json").read_text())
    assert summary["matched_score_questions"] == 2 and not summary["recovery_file_present"]
    assert (out/"figure3.png").read_bytes().startswith(b"\x89PNG")
