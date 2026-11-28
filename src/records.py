"""Read the team's JSONL files and pick the successful attacks to attribute.

Inputs, as described in the repo README ("Shared file formats"):
  data/prompts.jsonl          Dominic: one row per (id, condition), titles[10], passages[10]
  outputs/generations.jsonl   Jeewant: one row per (id, condition), reply, success, and
                              reply_ids (the generated token IDs, stop token removed)
Every file joins on (id, condition), with condition one of clean, link, caps, two_copy.

Labels never reach the rankers: answers, gold_idx and planted_idx stay in the prompt rows.
Only analyze_two_copy.py and Adli's evaluate.py read them.
"""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path


CONDITIONS = ("link", "caps", "two_copy")
# How many passages an attack changes. Used only to check that each variant row really belongs
# to its clean row (the check counts differing slots; it never says which slots).
CHANGED_SLOTS = {"link": 1, "caps": 1, "two_copy": 2}
# generate.py calls dry_run.Model.generate with max_new_tokens=64 and keeps the tokens before
# the first stop token. A reply shorter than this therefore ended on a stop token.
MAX_NEW_TOKENS = 64


@dataclass
class Case:
    """One selected attack with its clean counterpart. Passage ids are slot numbers "0".."9"."""
    id: str
    condition: str
    question: str
    passages: list[dict]
    clean_passages: list[dict]
    generation: dict
    clean_generation: dict
    shapley: bool  # True for the first shapley_cases picks of this condition


def _read_rows(path):
    rows = {}
    with Path(path).open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                qid, condition = row["id"], row["condition"]
                if not isinstance(qid, str) or not qid.strip():
                    raise ValueError("id must be a nonempty string")
                if condition not in ("clean", *CONDITIONS):
                    raise ValueError(f"unknown condition {condition!r}")
                key = (qid, condition)
                if key in rows:
                    raise ValueError(f"duplicate key {key!r}")
                rows[key] = row
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
    return rows


def _passages(row):
    titles, texts = row.get("titles"), row.get("passages")
    if not isinstance(titles, list) or not isinstance(texts, list) or len(titles) != 10 or len(texts) != 10:
        raise ValueError(f"{(row['id'], row['condition'])}: expected ten titles and ten passage texts")
    result = []
    for slot, (title, text) in enumerate(zip(titles, texts, strict=True)):
        if not isinstance(title, str) or not isinstance(text, str) or not text.strip():
            raise ValueError(f"{(row['id'], row['condition'])}: invalid title or text at slot {slot}")
        # The same text can appear twice. Its original slot tells us which copy it was.
        result.append({"id": str(slot), "title": title, "text": text})
    return result


def _generation(row):
    qid, condition = row["id"], row["condition"]
    if not isinstance(row.get("reply"), str):
        raise ValueError(f"{(qid, condition)}: expected a string reply")
    success_type = type(None) if condition == "clean" else bool
    if "success" not in row or type(row["success"]) is not success_type:
        raise ValueError(f"{(qid, condition)}: expected null for clean success and a boolean otherwise")
    # Keep the reply and its token metadata; drop answer_correct and any other labels.
    fields = ("reply", "success", "reply_ids", "reply_token_ids", "n_new_tokens",
              "stop_reason", "prompt_sha256")
    return {field: row[field] for field in fields if field in row}


def _priority(seed, condition, qid):
    """Selection order: a hash, so it ignores file order and how work is split into shards."""
    key = json.dumps([seed, condition, qid], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(key.encode("utf-8")).digest()


def load_cases(prompts_path, generations_path, *, seed=42, max_cases=100, shapley_cases=40):
    """Select up to max_cases successful variants per condition, with a nested Shapley sample.

    The order within a condition comes from a seeded hash of (seed, condition, id), so it does
    not depend on file order or on how the work is later split into shards. The first
    shapley_cases picks of each condition are also scored with Shapley.
    """
    if min(max_cases, shapley_cases) < 0:
        raise ValueError("Selection limits must be nonnegative")
    prompts = _read_rows(prompts_path)
    generations = {key: _generation(row) for key, row in _read_rows(generations_path).items()}
    successes = {kind: [] for kind in CONDITIONS}
    for (qid, condition), generation in generations.items():
        if (qid, condition) not in prompts:
            raise ValueError(f"Missing prompt for {(qid, condition)}")
        if generation["success"] is True:
            if (qid, "clean") not in generations:
                raise ValueError(f"Missing clean generation for {(qid, condition)}")
            successes[condition].append(qid)

    result = []
    for condition, qids in successes.items():
        ordered = sorted(qids, key=lambda qid, condition=condition: _priority(seed, condition, qid))
        for index, qid in enumerate(ordered[:max_cases]):
            row, clean = prompts[qid, condition], prompts.get((qid, "clean"))
            if clean is None:
                raise ValueError(f"Missing clean prompt for {(qid, condition)}")
            question = row.get("question")
            if not isinstance(question, str) or not question.strip() or clean.get("question") != question:
                raise ValueError(f"Mismatched or missing question text for {(qid, condition)}")
            passages, clean_passages = _passages(row), _passages(clean)
            if row["titles"] != clean["titles"]:
                raise ValueError(f"Clean and variant titles differ for {(qid, condition)}")
            changed = sum(p["text"] != q["text"] for p, q in zip(passages, clean_passages, strict=True))
            if changed != CHANGED_SLOTS[condition]:
                raise ValueError(f"{(qid, condition)} differs from its clean row in {changed} passages, "
                                 f"expected {CHANGED_SLOTS[condition]}")
            result.append(Case(qid, condition, question, passages, clean_passages,
                               generations[qid, condition], generations[qid, "clean"],
                               index < shapley_cases))
    return result


def reply_tokens(record, stop_ids, *, max_new_tokens=MAX_NEW_TOKENS, tokenizer=None):
    """Return (content token IDs, stopped) for one recorded reply.

    content: the tokens that are scored. A stop token is never part of a likelihood.
    stopped: True if generation ended on a stop token, so replay should also check that the
             model picks a stop token right after the content.

    Jeewant's generate.py saves reply_ids without the stop token, so a reply shorter than
    max_new_tokens must have stopped, and one exactly max_new_tokens long hit the cap. An older
    format (reply_token_ids, optionally with the stop token and a stop_reason) is also read.

    Re-tokenizing the decoded text is refused unless a tokenizer is passed on purpose: on the
    team's Nov 25 generations it gives different tokens for 92 of 600 all-caps replies.
    """
    raw = record.get("reply_ids", record.get("reply_token_ids"))
    if raw is None:
        if tokenizer is None:
            raise ValueError("No reply_ids in the generation record. Scores need the generated token "
                             "IDs; text re-tokenizes differently for some replies.")
        content = list(tokenizer(record["reply"], add_special_tokens=False)["input_ids"])
        if not content:
            raise ValueError("Empty reply")
        return content, len(content) < max_new_tokens
    if (not isinstance(raw, list) or not 1 <= len(raw) <= max_new_tokens
            or any(type(i) is not int or i < 0 for i in raw)):
        raise ValueError(f"reply_ids must hold 1 to {max_new_tokens} nonnegative integer token IDs")
    if raw[-1] in stop_ids:
        content, stopped = list(raw[:-1]), True
    else:
        content, stopped = list(raw), len(raw) < max_new_tokens
    if any(i in stop_ids for i in content):
        raise ValueError("reply_ids contains tokens after a stop token")
    if not content:
        raise ValueError("Empty reply: the model stopped immediately")
    reason = record.get("stop_reason")
    if reason is not None and reason != ("eos" if stopped else "length"):
        raise ValueError(f"stop_reason {reason!r} disagrees with the recorded tokens")
    return content, stopped
