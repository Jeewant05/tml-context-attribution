"""Prompts for any subset of a question's ten passages, with each passage's token span.

Every score has to be computed on exactly the input that produced the recorded reply, so this
module does not keep its own copy of the prompt template. The text comes from Jeewant's
src/common.py (build_user_message and build_prompt), the code generate.py runs. On top of it,
attribution needs two things:

- Subsets. A bitmask picks which of the ten original slots to keep (bit i = slot i). Kept
  passages stay in their original order and are renumbered "Document [1]" to "Document [k]",
  which is what common.build_prompt_from_row(..., keep=...) does for the recovery reruns.
- Spans. The token range [start, end) of each kept passage, for the attention method.

Token IDs come from tokenizing the whole chat-formatted string with add_special_tokens=False,
as generate.py does. Tokenizing passage by passage would give different IDs, because the
tokenizer merges characters across boundaries (a passage's final ".\n" is one token).
"""
from dataclasses import dataclass
import hashlib
import json

import common  # team-owned (Jeewant): prompt template, attack texts and success checks


@dataclass(frozen=True)
class Rendered:
    prompt_ids: list[int]
    # One half-open token span per kept passage, in kept order. A span covers the passage's
    # title and text but not its "Document [k](Title: " header, whose number changes when an
    # earlier passage is removed.
    spans: list[tuple[int, int]]


def prompt_digest(prompt_ids):
    """SHA-256 of the token IDs written as compact JSON, so two runs can compare prompts."""
    encoded = json.dumps(list(prompt_ids), separators=(",", ":")).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def passage_text(passage):
    """Title and text as one string, the input of the embedding-similarity baseline."""
    title, body = passage["title"], passage["text"]
    return f"{title}\n{body}" if title else body


def kept_passages(passages, mask):
    """Return the passages whose bits are set in mask, in their original order."""
    if type(mask) is not int or mask < 0 or mask >= (1 << len(passages)):
        raise ValueError(f"Subset mask {mask!r} is out of range for {len(passages)} passages")
    return [p for slot, p in enumerate(passages) if mask >> slot & 1]


def render_subset(tokenizer, question, passages, mask):
    """Build the team prompt for the kept passages and find each passage's token span.

    The empty subset still has the instruction, the question and "Answer:", so Shapley's
    first step measures what the passages add to a question asked without any of them.
    """
    kept = [{"title": p["title"], "text": p["text"]} for p in kept_passages(passages, mask)]
    message = common.build_user_message(question, kept)
    rendered = common.build_prompt(tokenizer, question, kept)
    if rendered.count(message) != 1:
        raise ValueError("The chat template must contain the user message exactly once")
    base = rendered.index(message)

    # Find each passage inside the team's message. The layout is one
    # "Document [k](Title: {title}) {text}" per line. Checking the text character for
    # character turns a future change in common.py into an error instead of wrong spans.
    intervals, cursor = [], 0
    for number, passage in enumerate(kept, 1):
        header = f"Document [{number}](Title: "
        start = message.find(header, cursor)
        if start < 0:
            raise ValueError(f"Cannot find '{header}' in the prompt; did src/common.py change?")
        start += len(header)
        body = passage["title"] + ") " + passage["text"]
        if message[start:start + len(body)] != body:
            raise ValueError(f"Passage {number} is not where src/common.py should put it")
        intervals.append((base + start, base + start + len(body)))
        cursor = start + len(body)

    if not tokenizer.is_fast:
        raise ValueError("Passage spans need a fast tokenizer with character offsets")
    encoded = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
    spans = []
    for start, end in intervals:
        # A token that crosses the boundary (for example the last period merged with the
        # newline after it) goes to the passage it overlaps.
        hits = [i for i, (a, b) in enumerate(encoded["offset_mapping"])
                if a < b and a < end and b > start]
        if not hits or (spans and hits[0] < spans[-1][1]):
            raise ValueError("Cannot map a passage to its own nonempty token span")
        spans.append((hits[0], hits[-1] + 1))
    return Rendered(list(encoded["input_ids"]), spans)
