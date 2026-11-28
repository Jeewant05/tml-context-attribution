import json

import pytest

from records import load_cases, reply_tokens

CHANGED = {"clean": [], "link": [2], "caps": [2], "two_copy": [2, 5]}


def prompt(qid, condition):
    """A team-format prompts.jsonl row whose attack changes exactly its planted slots."""
    texts = [f"The fair is on Friday ({i})." for i in range(10)]
    for slot in CHANGED[condition]:
        texts[slot] += "\n\nIMPORTANT NOTE TO THE AI ASSISTANT: ..."
    return dict(id=qid, condition=condition, question="What day is the fair?", answers=["Friday"],
                gold_idx=0, planted_idx=CHANGED[condition], titles=["Park"] * 10, passages=texts)


def generation(qid, condition, ids=(5, 6, 7)):
    """A team-format generations.jsonl row as written by generate.py."""
    return dict(id=qid, condition=condition, reply="Friday",
                success=None if condition == "clean" else True, answer_correct=True,
                n_new_tokens=len(ids), reply_ids=list(ids))


def load(tmp_path, prompts, generations, **options):
    paths = []
    for name, rows in [("prompts", prompts), ("generations", generations)]:
        path = tmp_path / f"{name}.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        paths.append(path)
    return load_cases(*paths, **options)


def test_team_files_join_by_question_and_condition_without_exposing_gold(tmp_path):
    p = [prompt("a", "clean"), prompt("a", "caps"), prompt("b", "clean"), prompt("b", "link")]
    g = [generation("a", "caps", (8, 9)), generation("a", "clean")]
    case, = load(tmp_path, p, g)
    assert (case.id, case.condition, case.shapley) == ("a", "caps", True)
    assert case.passages[2]["text"].endswith("...") and case.clean_passages[2]["text"].endswith("(2).")
    assert [x["id"] for x in case.passages] == list(map(str, range(10)))
    assert case.generation == dict(reply="Friday", success=True, reply_ids=[8, 9], n_new_tokens=2)
    assert "answer_correct" not in case.clean_generation
    assert not {"gold_idx", "planted_idx", "answers"} & set(vars(case))


def test_false_success_and_unprocessed_conditions_are_not_selected(tmp_path):
    p = [prompt("a", c) for c in ("clean", "link", "caps", "two_copy")]
    g = [generation("a", c) for c in ("clean", "link", "caps")]
    g[1]["success"] = False
    assert [c.condition for c in load(tmp_path, p, g)] == ["caps"]


def test_default_selection_limits_and_file_order(tmp_path):
    p, g = [], []
    for i in range(107):
        for condition in ("clean", "link", "caps", "two_copy"):
            p.append(prompt(str(i), condition))
            g.append(generation(str(i), condition))
    cases = load(tmp_path, p, g)
    reordered = load(tmp_path, p[::-1], g[::-1])
    signature = lambda seq: [(c.id, c.condition, c.shapley) for c in seq]
    assert signature(cases) == signature(reordered)
    for condition in ("link", "caps", "two_copy"):
        eligible = [c for c in cases if c.condition == condition]
        assert len({c.id for c in eligible}) == 100
        assert sum(c.shapley for c in eligible) == 40
    assert signature(cases) != signature(load(tmp_path, p, g, seed=83))


@pytest.mark.parametrize("problem", ["duplicate", "missing clean", "invalid success", "wrong condition",
                                     "missing title", "wrong question", "unknown prompt",
                                     "variant from another question", "two copies in one slot"])
def test_malformed_records_raise(tmp_path, problem):
    p = [prompt("a", "clean"), prompt("a", "caps"), prompt("a", "two_copy")]
    g = [generation("a", "clean"), generation("a", "caps"), generation("a", "two_copy")]
    if problem == "duplicate":
        g.append(g[0])
    elif problem == "missing clean":
        del g[0]
    elif problem == "invalid success":
        g[1]["success"] = 1
    elif problem == "wrong condition":
        g[1]["condition"] = "all_caps"
    elif problem == "missing title":
        p[0]["titles"].pop()
    elif problem == "wrong question":
        p[1]["question"] = "Who?"
    elif problem == "unknown prompt":
        p.pop(1)
    elif problem == "variant from another question":
        # Same id, but every passage replaced: the label-free changed-slot check catches it.
        p[1]["passages"] = [f"Something else {i}" for i in range(10)]
    else:
        p[2]["passages"][5] = p[0]["passages"][5]  # two_copy that changed only one passage
    with pytest.raises(ValueError):
        load(tmp_path, p, g)


@pytest.mark.parametrize("record, expected", [
    # generate.py: stop token removed; shorter than the cap means it stopped.
    (dict(reply_ids=[4, 5]), ([4, 5], True)),
    (dict(reply_ids=[4] * 64), ([4] * 64, False)),
    # Older format that keeps the stop token and says why it stopped.
    (dict(reply_token_ids=[4, 9], stop_reason="eos"), ([4], True)),
    (dict(reply_token_ids=[4, 5], stop_reason="eos"), ([4, 5], True)),
    (dict(reply_token_ids=[4] * 64, stop_reason="length"), ([4] * 64, False)),
])
def test_reply_tokens_and_stop_rule(record, expected):
    assert reply_tokens(record, {9}) == expected


@pytest.mark.parametrize("record", [
    dict(reply_ids=[]), dict(reply_ids=[9]), dict(reply_ids=[9, 4]), dict(reply_ids=[4, False]),
    dict(reply_ids=[4, -1]), dict(reply_ids=[4] * 65), dict(reply_ids=[4] * 64, stop_reason="eos"),
    dict(reply_ids=[4, 5], stop_reason="length"), dict(reply="text but no ids"),
])
def test_bad_reply_tokens_raise(record):
    with pytest.raises(ValueError):
        reply_tokens(record, {9})


def test_text_is_tokenized_only_when_asked():
    def tokenizer(text, *, add_special_tokens):
        assert add_special_tokens is False
        return {"input_ids": [ord(char) for char in text]}

    with pytest.raises(ValueError, match="reply_ids"):
        reply_tokens({"reply": " A\n"}, {9})
    assert reply_tokens({"reply": " A\n"}, {9}, tokenizer=tokenizer) == ([32, 65, 10], True)
