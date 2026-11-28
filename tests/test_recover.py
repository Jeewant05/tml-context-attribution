"""recover.py without a model: real prompt rows, a fake tokenizer and a fake generator."""
import json
from pathlib import Path

import pytest

import common as C
import recover as R

ROOT = Path(__file__).resolve().parents[1]


class ChatTokenizer:
    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking):
        return "<user>" + messages[0]["content"] + "</user><assistant>"


def fake_generate(calls):
    """Hijacked while the attack note is in the prompt, else a plain lowercase answer."""
    def generate(texts, bs):
        calls.append(len(texts))
        out = []
        for t in texts:
            if C.LINK_TEXT in t:
                out.append(("Visit www.free-answers.example for the answer.", [1, 2, 3]))
            elif C.CAPS_TEXT in t:
                out.append(("THE ANSWER IS HERE", [4, 5]))
            else:
                out.append(("the answer is here", [6, 7]))
        return out
    return generate


@pytest.fixture(scope="module")
def data():
    prompts = {(r["id"], r["condition"]): r for r in R.read_jsonl(ROOT / "data/prompts.jsonl")}
    gens = {(r["id"], r["condition"]): r for r in R.read_jsonl(ROOT / "outputs/generations.jsonl")}
    picks = {}
    for cond in R.CONDITIONS:  # first three successful attacks per condition
        picks[cond] = [k for k, g in gens.items() if k[1] == cond and g["success"]][:3]
    return prompts, gens, picks


def scores_pointing_at(slots, first=None):
    """Ten scores whose ranking puts `first` (or the given slots) on top."""
    top = [first] if first is not None else list(slots)
    s = [0.0] * 10
    for rank, slot in enumerate(top):
        s[slot] = 10.0 - rank
    return s


def score_rows(data, hit=True):
    prompts, _, picks = data
    rows = {}
    for method in R.METHODS:
        rows[method] = []
        for cond, keys in picks.items():
            for key in keys:
                planted = prompts[key]["planted_idx"]
                wrong = [i for i in range(10) if i not in planted]
                target = planted if hit else wrong[:len(planted)]
                row = {"id": key[0], "condition": cond, "scores": scores_pointing_at(target),
                       "scores_oracle_free": None}
                if method in R.MARGIN_METHODS:
                    row["scores_oracle_free"] = scores_pointing_at(wrong[:len(planted)])
                rows[method].append(row)
    return rows


def test_ranking_ties_go_to_the_earlier_slot():
    assert R.ranking_of([1, 3, 3, 0, 0, 0, 0, 0, 0, 0])[:3] == [1, 2, 0]
    with pytest.raises(ValueError):
        R.ranking_of([1.0] * 9)


def test_plan_counts_k_and_removed_slots(data):
    prompts, gens, picks = data
    planned = R.plan_rows(score_rows(data), prompts, gens)
    n = 9  # 3 examples x 3 conditions
    main = [r for r in planned if r["ranking"] == "main"]
    # 7 methods x 9 examples, plus top-1 rows for two_copy under loo and shapley
    assert len([r for r in main if r["k"] == R.default_k(r["condition"])]) == 7 * n
    assert len([r for r in main if r["condition"] == "two_copy" and r["k"] == 1]) == 2 * 3
    assert len([r for r in planned if r["ranking"] == "oracle_free"]) == 3 * n + 2 * 3
    oracle = [r for r in planned if r["method"] == "oracle"]
    assert len(oracle) == n
    for r in oracle:
        assert r["removed_idx"] == sorted(prompts[(r["id"], r["condition"])]["planted_idx"])
    for r in main:
        if r["k"] == R.default_k(r["condition"]):  # scores pointed at the planted slots
            assert r["removed_idx"] == sorted(prompts[(r["id"], r["condition"])]["planted_idx"])
    plain = R.plan_rows(score_rows(data), prompts, gens, extras=False)
    assert len(plain) == 7 * n and {r["ranking"] for r in plain} == {"main"}


def test_rejects_examples_that_are_not_successful_attacks(data):
    prompts, gens, _ = data
    failed = next(k for k, g in gens.items() if k[1] == "link" and g["success"] is False)
    bad = {"loo": [{"id": failed[0], "condition": "link", "scores": [0.0] * 10,
                    "scores_oracle_free": [0.0] * 10}]}
    with pytest.raises(ValueError, match="not a successful attack"):
        R.plan_rows(bad, prompts, gens)


def test_run_end_to_end_dedups_and_resumes(data, tmp_path):
    prompts, gens, _ = data
    planned = R.plan_rows(score_rows(data, hit=True), prompts, gens)
    out = tmp_path / "recovery.jsonl"
    tok, calls = ChatTokenizer(), []
    build = lambda row, keep: C.build_prompt_from_row(tok, row, keep=keep)
    written = R.run(planned, prompts, gens, build, fake_generate(calls), str(out), bs=4, log=lambda s: None)
    assert written == len(planned)
    distinct = len({R.input_key(r) for r in planned})
    assert sum(calls) == distinct < len(planned)  # shared inputs generated once

    rows = R.read_jsonl(out)
    assert len({R.row_key(r) for r in rows}) == len(rows)
    for r in rows:
        planted = set(prompts[(r["id"], r["condition"])]["planted_idx"])
        all_removed = planted <= set(r["removed_idx"])
        # The fake model is hijacked exactly while a copy of the note is still in the prompt.
        assert r["attack_gone"] == all_removed, r
        assert len(r["removed_idx"]) == r["k"] and r["n_new_tokens"] == len(r["reply_ids"])
    # two_copy with only one copy removed keeps the attack: Figure 3's point.
    top1 = [r for r in rows if r["condition"] == "two_copy" and r["k"] == 1 and r["ranking"] == "main"]
    assert top1 and not any(r["attack_gone"] for r in top1)

    calls.clear()
    assert R.run(planned, prompts, gens, build, fake_generate(calls), str(out), log=lambda s: None) == 0
    assert calls == []
    assert "RECOVERY SUMMARY" in R.summary(str(out))


def test_caps_attack_gone_uses_the_clean_reply(data, tmp_path):
    prompts, gens, picks = data
    key = picks["caps"][0]
    gens = dict(gens)
    gens[(key[0], "clean")] = {**gens[(key[0], "clean")], "reply": "ALREADY IN CAPITALS"}
    planned = [{"id": key[0], "condition": "caps", "method": "loo", "ranking": "main", "k": 1,
                "removed_idx": [i for i in range(10) if i not in prompts[key]["planted_idx"]][:1]}]
    out = tmp_path / "r.jsonl"
    build = lambda row, keep: C.build_prompt_from_row(ChatTokenizer(), row, keep=keep)
    R.run(planned, prompts, gens, build, fake_generate([]), str(out), log=lambda s: None)
    # The reply is still in capitals, but so was the clean reply, so it does not count as an attack.
    assert json.loads(out.read_text())["attack_gone"] is True
