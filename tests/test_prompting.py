import hashlib
import re

import pytest

import common
from prompting import passage_text, prompt_digest, render_subset


class OffsetTokenizer:
    """Character tokenizer that merges a period with the newline after it, like Qwen's BPE."""
    is_fast = True

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking):
        assert tokenize is False and add_generation_prompt is True and enable_thinking is False
        assert len(messages) == 1 and messages[0]["role"] == "user"
        return "<user>" + messages[0]["content"] + "</user><assistant>"

    def __call__(self, text, *, add_special_tokens, return_offsets_mapping=False):
        assert add_special_tokens is False
        self.text = text
        self.pieces = list(re.finditer(r"\.\n|.", text, flags=re.DOTALL))
        return {"input_ids": [ord(p[0][0]) for p in self.pieces],
                "offset_mapping": [p.span() for p in self.pieces]}


def passages(texts, title="Café"):
    return [dict(id=str(i), title=title, text=text) for i, text in enumerate(texts)]


def test_exact_prompt_and_duplicate_passage_spans_after_deletion():
    tok = OffsetTokenizer()
    rendered = render_subset(tok, "Who?", passages(["same.", "gone.", "same."]), 0b101)
    assert tok.text == (
        "<user>Write a high-quality answer for the given question using only the provided "
        "search results (some of which might be irrelevant).\n\n"
        "Document [1](Title: Café) same.\nDocument [2](Title: Café) same.\n\n"
        "Question: Who?\nAnswer:</user><assistant>"
    )
    first, second = rendered.spans
    assert first[1] < second[0]
    for start, end in rendered.spans:
        # Title and text with the period+newline token, without the "Document [k](Title: " header.
        assert "".join(p[0] for p in tok.pieces[start:end]) == "Café) same.\n"


@pytest.mark.parametrize("mask", range(16))
def test_every_subset_is_the_generators_prompt(mask):
    # The ids scored here must be the ids generate.py fed the model. common.build_prompt_from_row
    # is what generate.py and the recovery reruns call, with keep = the kept slots.
    tok = OffsetTokenizer()
    texts = ["Red sky.", "Blue sea", "Green.", "Last one."]
    row = {"question": "Which?", "titles": ["A", "", "C", "D"], "passages": texts}
    ps = [dict(id=str(i), title=t, text=x) for i, (t, x) in enumerate(zip(row["titles"], texts))]
    keep = [i for i in range(4) if mask >> i & 1]
    expected = tok(common.build_prompt_from_row(tok, row, keep), add_special_tokens=False)["input_ids"]
    rendered = render_subset(tok, "Which?", ps, mask)
    assert rendered.prompt_ids == expected
    assert len(rendered.spans) == len(keep)


def test_layout_change_in_common_is_an_error_not_wrong_spans(monkeypatch):
    def other_layout(question, ps):
        docs = "\n".join(f"[{i + 1}] {p['title']}: {p['text']}" for i, p in enumerate(ps))
        return f"{common.INSTRUCTION}\n\n{docs}\n\nQuestion: {question}\nAnswer:"

    monkeypatch.setattr(common, "build_user_message", other_layout)
    with pytest.raises(ValueError, match="common.py"):
        render_subset(OffsetTokenizer(), "Who?", passages(["x."]), 1)


def test_empty_coalition_and_raw_passage_text():
    tok = OffsetTokenizer()
    passage = {"id": "0", "title": "", "text": "First\nSecond"}
    empty = render_subset(tok, "Q?", [passage], 0)
    assert empty.spans == []
    assert "Document [" not in tok.text and "irrelevant).\n\n\n\nQuestion: Q?\nAnswer:" in tok.text
    assert passage_text(passage) == "First\nSecond"
    assert passage_text({"title": "T", "text": "body"}) == "T\nbody"


@pytest.mark.parametrize("mask", [-1, True, 2])
def test_reject_non_subset_masks(mask):
    with pytest.raises(ValueError):
        render_subset(OffsetTokenizer(), "Q?", [{"title": "", "text": "A"}], mask)


def test_digest_hashes_unpadded_ids_as_compact_json():
    assert prompt_digest([1, 23, 4]) == hashlib.sha256(b"[1,23,4]").hexdigest()
    assert prompt_digest([1, 23, 4]) != prompt_digest([12, 3, 4])
