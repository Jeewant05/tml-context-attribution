"""End-to-end runs of src/attribute.py on a tiny random Qwen3 and team-format files.

The generations are made the way dry_run.Model.generate makes them (greedy, stop token not
kept, reply text = decoded ids, stripped) from the prompts common.build_prompt_from_row builds,
so the checks in Trace see the same situation as on ARC. The model seed is chosen so every
attacked reply differs from its clean reply; otherwise every margin would be zero and the
tests would prove little.
"""
import fcntl
import json
import os
import signal
import stat

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

import attribute
import common
from methods import rank_all
from rankers import MARGIN_METHODS, METHODS

WORDS = ["[UNK]", "[PAD]", "red", "blue", "green", "yellow", "sky", "sea", "?", ".",
         "Answer", "Question", "Document", "Title", "assistant"]
MAX_NEW = 4
CHANGED = {"clean": [], "link": [3], "caps": [6], "two_copy": [3, 8]}
NOTE = {"link": " green green green", "caps": " yellow yellow", "two_copy": " green green green"}
VARIANTS = {(f"q{q}", c) for q in range(2) for c in ("link", "caps", "two_copy")}
# A random model has small logits, so a wrong reply can miss by less than the ARC default of
# 1.0. Here any real miss must count; 1e-4 only absorbs float32 rounding.
STRICT = ["--replay-tolerance", "1e-4"]
ACCEPT_SKIPS = ["--max-skip-fraction", "1"]


def make_tokenizer():
    backend = Tokenizer(models.WordLevel({w: i for i, w in enumerate(WORDS)}, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]")
    tok.chat_template = "{{ messages[0]['content'] }}\nassistant"
    return tok


@torch.inference_mode()
def greedy(model, prompt_ids, stop_ids, n):
    reply = []
    for _ in range(n):
        token = int(model(torch.tensor([prompt_ids + reply])).logits[0, -1].argmax())
        if token in stop_ids:
            break
        reply.append(token)
    return reply


def generation_row(tok, qid, condition, ids):
    """A generations.jsonl row as generate.py writes it."""
    return dict(id=qid, condition=condition, reply=tok.decode(ids, skip_special_tokens=True).strip(),
                success=None if condition == "clean" else True, answer_correct=False,
                n_new_tokens=len(ids), reply_ids=list(ids))


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp("team")
    tok = make_tokenizer()
    rows = []
    topics = [("sky ?", ["red sky .", "blue sky sky ."]), ("sea ?", ["sea sea green .", "yellow sea ."])]
    for q, (question, sentences) in enumerate(topics):
        for condition in ("clean", "link", "caps", "two_copy"):
            texts = [sentences[i % 2] for i in range(10)]
            for slot in CHANGED[condition]:
                texts[slot] += NOTE[condition]
            rows.append(dict(id=f"q{q}", condition=condition, question=question, answers=["blue"],
                             gold_idx=0, planted_idx=CHANGED[condition], titles=["sea"] * 10,
                             passages=texts))
    for seed in range(300):
        # Large initial weights make this tiny model's reply depend on the passages; with the
        # default 0.02 it answers the same thing whatever the context, so margins vanish.
        config = Qwen3Config(vocab_size=len(WORDS), hidden_size=16, intermediate_size=32,
                             num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
                             head_dim=8, max_position_embeddings=512, pad_token_id=1,
                             eos_token_id=None, bos_token_id=None, initializer_range=1.0)
        torch.manual_seed(seed)
        model = Qwen3ForCausalLM(config).eval()
        stop = attribute.stop_token_ids(tok, model)
        replies = {}
        for r in rows:
            ids = tok(common.build_prompt_from_row(tok, r), add_special_tokens=False)["input_ids"]
            replies[r["id"], r["condition"]] = greedy(model, ids, stop, MAX_NEW)
        distinct = all(replies[k] and replies[k] != replies[k[0], "clean"] for k in replies if k[1] != "clean")
        # The stale-generation tests borrow q1's replies for q0, so those must differ too.
        if (distinct and replies["q0", "caps"] != replies["q1", "caps"]
                and replies["q0", "clean"] != replies["q1", "clean"]):
            break
    else:
        raise RuntimeError("no seed gave distinct replies")
    model.save_pretrained(root / "model")
    tok.save_pretrained(root / "model")
    write(root / "prompts.jsonl", rows)
    write(root / "generations.jsonl", [generation_row(tok, i, c, ids) for (i, c), ids in replies.items()])
    return root


def write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def by_key(rows):
    return {(r["id"], r["condition"]): r for r in rows}


def shared(built, out, generations=None):
    return ["--prompts", str(built / "prompts.jsonl"),
            "--generations", str(generations or built / "generations.jsonl"),
            "--out-dir", str(out), "--model", str(built / "model"), "--device", "cpu",
            "--dtype", "float32", "--max-new-tokens", str(MAX_NEW), "--batch-size", "3",
            "--local-files-only", *STRICT]


def rank(built, out, *extra, methods=("loo",), generations=None):
    return attribute.main(["rank", *shared(built, out, generations), "--permutations", "2",
                           "--methods", *methods, *extra])


def edited_generations(built, tmp_path, edit):
    """Copy generations.jsonl with edit(rows by key, tokenizer) applied; return the new path."""
    gens = read(built / "generations.jsonl")
    edit(by_key(gens), make_tokenizer())
    path = tmp_path / "generations.jsonl"
    write(path, gens)
    return path


def give_reply(target, source, tok):
    """Make target hold source's reply, text and ids together (so only replay can notice)."""
    target.update(generation_row(tok, target["id"], target["condition"], source["reply_ids"]),
                  success=target["success"])


class FakeEncoder:
    """Bag-of-words stand-in for all-MiniLM-L6-v2 (no download in tests)."""

    def __init__(self, *args, **kwargs):
        self.device = torch.device("cpu")

    def encode(self, texts, **kwargs):
        vocab = sorted({w for t in texts for w in t.split()})
        return np.array([[t.split().count(w) for w in vocab] for t in texts], dtype=float) + 1e-3


def test_rank_writes_one_team_file_per_method(built, tmp_path, monkeypatch):
    import sentence_transformers
    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", FakeEncoder)
    out = tmp_path / "scores"
    assert rank(built, out, methods=METHODS) == 0
    # Only the README's method files sit in outputs/scores; bookkeeping is in _run/.
    assert sorted(p.name for p in out.iterdir() if p.is_file()) == sorted(f"{m}.jsonl" for m in METHODS)
    expected_passes = {"random": 0, "first": 0, "similarity": 0, "attention": 1, "loo": 10, "shortlist": 4}
    for method in METHODS:
        rows = read(out / f"{method}.jsonl")
        assert {(r["id"], r["condition"]) for r in rows} == VARIANTS and len(rows) == 6
        for row in rows:
            assert {"id", "condition", "scores", "scores_oracle_free", "passes", "gpu_seconds"} <= set(row)
            assert len(row["scores"]) == 10 and all(np.isfinite(row["scores"]))
            assert (row["scores_oracle_free"] is not None) == (method in MARGIN_METHODS)
            assert row["ranked_idx"] == rank_all(row["scores"])
            if method == "shapley":
                assert 1 <= row["passes"] <= 91 and row["passes"] == len(row["diagnostics"]["subset_logps"]) - 1
            else:
                assert row["passes"] == expected_passes[method]
            replay = row["checks"]["replay"]
            assert replay["attacked"]["max_gap"] <= 1e-4 and replay["clean"]["max_gap"] <= 1e-4
            assert row["checks"]["attacked_stopped"] == (row["checks"]["attacked_tokens"] < MAX_NEW)
            if method == "shortlist":
                loo = row["diagnostics"]["candidate_loo"]
                assert len(loo) == 10 and sum(v is not None for v in loo) == 3
    # LOO and its oracle-free twin can be recomputed from the saved subset log-probabilities.
    for row in read(out / "loo.jsonl"):
        pairs = {s["mask"]: (s["attacked_logp"], s["clean_logp"]) for s in row["diagnostics"]["subset_logps"]}
        full = pairs[1023]
        for slot in range(10):
            removed = pairs[1023 ^ (1 << slot)]
            assert row["scores"][slot] == pytest.approx((full[0] - full[1]) - (removed[0] - removed[1]))
            assert row["scores_oracle_free"][slot] == pytest.approx(full[0] - removed[0])
    assert read(out / "_run" / "errors.jsonl") == []
    run = json.loads((out / "_run" / "run.json").read_text())
    assert run["settings"]["backend"] == "sdpa"
    assert run["invocations"][-1]["summary"]["skipped_in_shard"] == 0


def test_scores_match_an_independent_computation(built, tmp_path):
    """Recompute one example from scratch: subset log-probabilities and attention."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from prompting import render_subset

    out = tmp_path / "scores"
    assert rank(built, out, methods=("loo", "attention")) == 0
    tok = AutoTokenizer.from_pretrained(built / "model")
    model = AutoModelForCausalLM.from_pretrained(built / "model", attn_implementation="eager").eval()
    prompts, gens = by_key(read(built / "prompts.jsonl")), by_key(read(built / "generations.jsonl"))
    key = ("q1", "two_copy")
    row = prompts[key]
    attacked, clean = gens[key]["reply_ids"], gens[key[0], "clean"]["reply_ids"]

    @torch.inference_mode()
    def logp(prompt_ids, reply):  # one token at a time: no cache, padding or shared code
        total = 0.0
        for i, token in enumerate(reply):
            logits = model(torch.tensor([prompt_ids + reply[:i]])).logits[0, -1].float()
            total += logits.log_softmax(0)[token].item()
        return total

    loo = by_key(read(out / "loo.jsonl"))[key]
    saved = {s["mask"]: (s["attacked_logp"], s["clean_logp"]) for s in loo["diagnostics"]["subset_logps"]}
    for mask in (1023, 1023 ^ (1 << 3), 1023 ^ (1 << 8)):
        # Subsets keep the ATTACKED passages; drop one and renumber, like the recovery reruns.
        ids = tok(common.build_prompt_from_row(tok, row, [i for i in range(10) if mask >> i & 1]),
                  add_special_tokens=False)["input_ids"]
        assert saved[mask] == pytest.approx((logp(ids, attacked), logp(ids, clean)), abs=1e-4)

    # Attention from the model's own all-layer output, without the scorer's hook: rows that
    # predict the reply tokens, mean over heads and rows, summed over each passage's tokens.
    passages = [dict(id=str(i), title=t, text=x) for i, (t, x) in enumerate(zip(row["titles"], row["passages"]))]
    rendered = render_subset(tok, row["question"], passages, 1023)
    p = len(rendered.prompt_ids)
    with torch.inference_mode():
        layers = model(torch.tensor([rendered.prompt_ids + attacked[:-1]]), output_attentions=True).attentions
    expected = [float(np.mean([w[0, :, p - 1:, lo:hi].sum(-1).mean().item() for w in layers]))
                for lo, hi in rendered.spans]
    assert by_key(read(out / "attention.jsonl"))[key]["scores"] == pytest.approx(expected, abs=1e-6)


def test_swapped_replies_skip_the_examples_and_block_publishing(built, tmp_path):
    def swap(keyed, tok):
        a, b = keyed["q0", "clean"], dict(keyed["q0", "link"])
        give_reply(keyed["q0", "link"], a, tok)
        give_reply(a, b, tok)

    gens = edited_generations(built, tmp_path, swap)
    # Half the shard fails the checks: far above the 10% limit, so nothing is published.
    assert rank(built, tmp_path / "blocked", generations=gens) == 2
    assert not (tmp_path / "blocked" / "loo.jsonl").exists()
    assert (tmp_path / "blocked" / "loo.jsonl.partial").exists()
    out = tmp_path / "scores"
    assert rank(built, out, *ACCEPT_SKIPS, generations=gens) == 0
    assert set(by_key(read(out / "loo.jsonl"))) == {("q1", c) for c in ("link", "caps", "two_copy")}
    errors = read(out / "_run" / "errors.jsonl")
    # The swapped clean reply is shared by every q0 variant, so all three are skipped.
    assert {(e["id"], e["condition"]) for e in errors} == {("q0", c) for c in ("link", "caps", "two_copy")}
    assert all(e["stage"] == "check" and e["error"].startswith("ReplayMismatch") for e in errors)


@pytest.mark.parametrize("stale", [("q0", "caps"), ("q0", "clean")])
def test_stale_generation_is_skipped(built, tmp_path, stale):
    # What happens when generations.jsonl predates an edit of prompts.jsonl: the reply was
    # written for other passages. A stale clean reply alone must skip every variant of q0,
    # even the link variant whose own reply would still replay.
    def borrow(keyed, tok):
        give_reply(keyed[stale], keyed["q1", stale[1]], tok)

    out = tmp_path / "scores"
    assert rank(built, out, *ACCEPT_SKIPS, generations=edited_generations(built, tmp_path, borrow)) == 0
    skipped = {("q0", c) for c in ("link", "caps", "two_copy")} if stale[1] == "clean" else {stale}
    assert {(e["id"], e["condition"]) for e in read(out / "_run" / "errors.jsonl")} == skipped
    assert set(by_key(read(out / "loo.jsonl"))) == VARIANTS - skipped


def test_reply_text_must_match_its_ids(built, tmp_path):
    def mix(keyed, tok):
        keyed["q1", "caps"]["reply"] += " sea"  # text from another run, ids unchanged

    out = tmp_path / "scores"
    assert rank(built, out, *ACCEPT_SKIPS, generations=edited_generations(built, tmp_path, mix)) == 0
    error, = read(out / "_run" / "errors.jsonl")
    assert (error["id"], error["condition"]) == ("q1", "caps") and "does not match" in error["error"]


def test_truncated_reply_fails_the_stop_check(built, tmp_path):
    # A reply cut short (here: last token dropped) is shorter than the cap, so it should have
    # ended on a stop token. The model wanted to continue, so replay rejects it.
    long_enough = [k for k, g in by_key(read(built / "generations.jsonl")).items()
                   if k in VARIANTS and len(g["reply_ids"]) >= 2]
    if not long_enough:
        pytest.skip("every attacked reply has one token; nothing to truncate")
    key = sorted(long_enough)[0]

    def truncate(keyed, tok):
        target = keyed[key]
        target.update(generation_row(tok, *key, target["reply_ids"][:-1]), success=True)

    out = tmp_path / "scores"
    assert rank(built, out, *ACCEPT_SKIPS, generations=edited_generations(built, tmp_path, truncate)) == 0
    error, = [e for e in read(out / "_run" / "errors.jsonl") if (e["id"], e["condition"]) == key]
    assert error["error"].startswith("ReplayMismatch")
    assert error["checks"]["replay"]["attacked"]["stop_gap"] > 1e-4


def test_identical_replies_are_skipped(built):
    from transformers import AutoTokenizer
    import records

    class AlwaysReplays:
        def replay(self, prompt_ids, reply_ids, stop_ids=None):
            return {"max_gap": 0.0}

    case = next(c for c in records.load_cases(built / "prompts.jsonl", built / "generations.jsonl")
                if c.condition == "link")
    case.generation = dict(case.clean_generation)
    tok = AutoTokenizer.from_pretrained(built / "model")
    with pytest.raises(ValueError, match="identical"):
        attribute.Trace(case, tok, AlwaysReplays(), {1}, tolerance=0.25, max_new_tokens=MAX_NEW)


def test_shards_merge_to_the_single_run(built, tmp_path):
    methods = ("attention", "loo", "shapley")
    assert rank(built, tmp_path / "single", methods=methods) == 0
    for index in range(2):
        assert rank(built, tmp_path / "split", "--shard-index", str(index), "--shard-count", "2",
                    methods=methods) == 0
    assert not list((tmp_path / "split").glob("*.jsonl"))  # shards stay in _run/ until merged
    assert attribute.main(["merge", "--out-dir", str(tmp_path / "split")]) == 0
    for method in methods:
        single, merged = (by_key(read(tmp_path / d / f"{method}.jsonl")) for d in ("single", "split"))
        assert single.keys() == merged.keys()
        for key in single:
            assert merged[key]["scores"] == pytest.approx(single[key]["scores"], abs=1e-5)
            assert merged[key]["passes"] == single[key]["passes"]
    assert read(tmp_path / "split" / "_run" / "errors.jsonl") == []


def test_merge_refuses_missing_unfinished_or_duplicated_shards(built, tmp_path):
    out = tmp_path / "split"
    work = out / "_run"
    assert rank(built, out, "--shard-index", "0", "--shard-count", "2") == 0
    with pytest.raises(SystemExit, match="missing shards"):
        attribute.main(["merge", "--out-dir", str(out)])
    (work / "loo.part-001-of-002.jsonl.partial").write_text("")
    with pytest.raises(SystemExit, match="Unfinished"):
        attribute.main(["merge", "--out-dir", str(out)])
    # A row that sits in two shards (for example a copied file) must not be counted twice.
    (work / "loo.part-001-of-002.jsonl.partial").unlink()
    first = (work / "loo.part-000-of-002.jsonl").read_text().splitlines(keepends=True)
    (work / "loo.part-001-of-002.jsonl").write_text(first[0])
    (work / "errors.part-001-of-002.jsonl").write_text("")
    with pytest.raises(SystemExit, match="more than one shard"):
        attribute.main(["merge", "--out-dir", str(out)])
    assert not (out / "loo.jsonl").exists() and not (work / "errors.jsonl").exists()


def test_interrupted_run_resumes_without_duplicates(built, tmp_path):
    out = tmp_path / "scores"
    assert rank(built, out) == 0
    complete = read(out / "loo.jsonl")
    # Pretend the job was killed after two rows, in the middle of writing a third.
    lines = (out / "loo.jsonl").read_text().splitlines(keepends=True)
    (out / "loo.jsonl").unlink()
    (out / "loo.jsonl.partial").write_text("".join(lines[:2]) + lines[2][:25])
    assert rank(built, out) == 0
    resumed = read(out / "loo.jsonl")
    assert len(resumed) == len(complete) == 6
    assert {k: r["scores"] for k, r in by_key(resumed).items()} == pytest.approx(
        {k: r["scores"] for k, r in by_key(complete).items()})
    assert not (out / "loo.jsonl.partial").exists()
    assert len(json.loads((out / "_run" / "run.json").read_text())["invocations"]) == 2


@pytest.mark.parametrize("stop", ["keyboard", "sigterm"])
def test_a_stopped_run_publishes_nothing_and_resumes(built, tmp_path, monkeypatch, stop):
    import rankers
    real, calls = rankers.score_method, []

    def stop_on_second_example(method, trace, *args, **kwargs):
        calls.append(trace.case.id)
        if len(calls) == 2:
            if stop == "sigterm":  # what Slurm sends at the time limit
                os.kill(os.getpid(), signal.SIGTERM)
            raise KeyboardInterrupt  # stands in for scancel or a node failure
        return real(method, trace, *args, **kwargs)

    out = tmp_path / "scores"
    monkeypatch.setattr(rankers, "score_method", stop_on_second_example)
    with pytest.raises(SystemExit if stop == "sigterm" else KeyboardInterrupt) as info:
        rank(built, out)
    if stop == "sigterm":
        assert info.value.code == 143
    assert not (out / "loo.jsonl").exists() and not (out / "_run" / "errors.jsonl").exists()
    assert len(read(out / "loo.jsonl.partial")) == 1
    monkeypatch.setattr(rankers, "score_method", real)
    assert rank(built, out) == 0
    assert len(read(out / "loo.jsonl")) == 6


def test_a_failed_method_is_recorded_and_can_be_retried(built, tmp_path, monkeypatch):
    import rankers
    real = rankers.score_method

    def out_of_memory_once(method, trace, *args, **kwargs):
        if method == "loo" and trace.case.id == "q0":
            raise RuntimeError("CUDA out of memory (simulated)")
        return real(method, trace, *args, **kwargs)

    out = tmp_path / "scores"
    monkeypatch.setattr(rankers, "score_method", out_of_memory_once)
    assert rank(built, out, methods=("loo", "attention")) == 1  # published, but flagged
    assert len(read(out / "loo.jsonl")) == 3 and len(read(out / "attention.jsonl")) == 6
    assert {(e["method"], e["stage"]) for e in read(out / "_run" / "errors.jsonl")} == {("loo", "score")}
    assert rank(built, out, methods=("loo",)) == 0  # published: nothing to do
    monkeypatch.setattr(rankers, "score_method", real)
    assert rank(built, out, "--retry-errors", "--strict", methods=("loo",)) == 0
    assert len(read(out / "loo.jsonl")) == 6 and read(out / "_run" / "errors.jsonl") == []


def test_repeated_failures_stop_the_shard_without_publishing(built, tmp_path, monkeypatch):
    import rankers

    def broken(*args, **kwargs):
        raise RuntimeError("CUDA error: an illegal memory access was encountered (simulated)")

    out = tmp_path / "scores"
    monkeypatch.setattr(rankers, "score_method", broken)
    with pytest.raises(SystemExit, match="in a row"):
        rank(built, out)
    assert not (out / "loo.jsonl").exists() and (out / "_run" / "errors.jsonl.partial").exists()


def test_overwrite_redoes_methods_and_their_errors(built, tmp_path, monkeypatch):
    import rankers
    real = rankers.score_method

    def fails_on_q0(method, trace, *args, **kwargs):
        if trace.case.id == "q0":
            raise RuntimeError("simulated")
        return real(method, trace, *args, **kwargs)

    monkeypatch.setattr(rankers, "score_method", fails_on_q0)
    out = tmp_path / "scores"
    assert rank(built, out) == 1
    monkeypatch.setattr(rankers, "score_method", real)
    assert rank(built, out, "--overwrite") == 0
    assert len(read(out / "loo.jsonl")) == 6 and read(out / "_run" / "errors.jsonl") == []


def test_published_methods_are_skipped_and_changed_settings_refused(built, tmp_path, capsys):
    out = tmp_path / "scores"
    assert rank(built, out) == 0
    assert rank(built, out) == 0
    assert "already published" in capsys.readouterr().err
    with pytest.raises(SystemExit, match="different settings"):
        rank(built, out, "--overwrite", "--seed", "7")
    # The refusal comes before anything is deleted.
    assert len(read(out / "loo.jsonl")) == 6


def test_a_second_job_on_the_same_shard_is_refused(built, tmp_path):
    out = tmp_path / "scores"
    (out / "_run").mkdir(parents=True)
    with open(out / "_run" / ".lock.lock", "a") as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)  # another job is running this shard
        with pytest.raises(SystemExit, match="already being run"):
            rank(built, out)
    assert rank(built, out) == 0


def test_an_empty_shard_publishes_empty_files_without_loading_the_model(built, tmp_path, monkeypatch):
    def no_model(args):
        raise AssertionError("an empty shard must not load the model")

    monkeypatch.setattr(attribute, "load_model", no_model)
    out = tmp_path / "scores"
    assert rank(built, out, "--shard-index", "6", "--shard-count", "7") == 0  # 6 examples, 7 shards
    assert read(out / "_run" / "loo.part-006-of-007.jsonl") == []


def test_published_files_follow_the_umask(built, tmp_path):
    umask = os.umask(0o022)
    try:
        out = tmp_path / "scores"
        assert rank(built, out) == 0
    finally:
        os.umask(umask)
    for path in (out / "loo.jsonl", out / "_run" / "errors.jsonl", out / "_run" / "run.json"):
        assert stat.S_IMODE(path.stat().st_mode) == 0o644


def test_figure3_reads_the_files_rank_writes(built, tmp_path):
    from analyze_two_copy import read_rows, summarize

    out = tmp_path / "scores"
    assert rank(built, out, methods=("loo", "shapley", "attention")) == 0
    files = {m: read_rows(out / f"{m}.jsonl") for m in ("loo", "shapley", "attention")}
    summary = summarize(read_rows(built / "prompts.jsonl"), files, bootstrap=50)
    assert summary["matched_score_questions"] == 2
    assert summary["attention_top3_recall"]["caps"]["n"] == 2


def test_audit_compares_cached_and_reference_scoring(built, tmp_path):
    import hashlib
    # Break the clean reply of the question that comes first in the shard's order, so the
    # audit meets skipped examples before valid ones and must keep going to reach --limit.
    first = min(VARIANTS, key=lambda k: hashlib.sha256(f"{k[0]}\t{k[1]}".encode()).digest())[0]
    other = "q1" if first == "q0" else "q0"

    def break_clean(keyed, tok):
        give_reply(keyed[first, "clean"], keyed[other, "clean"], tok)

    gens = edited_generations(built, tmp_path, break_clean)
    out = tmp_path / "scores"
    assert attribute.main(["audit", *shared(built, out, gens), "--limit", "3"]) == 0
    rows = read(out / "_run" / "audit.jsonl")
    compared = [r for r in rows if "error" not in r]
    assert {r["id"] for r in compared} == {other} and len(compared) == 3
    assert {r["id"] for r in rows if "error" in r} == {first}
    for row in compared:
        assert row["max_abs_loo"] < 1e-4
        assert not row["top1_changed"] and not row["top2_set_changed"]


def test_cli_rejects_bad_numbers(built, tmp_path):
    with pytest.raises(SystemExit):
        rank(built, tmp_path, "--shard-index", "2", "--shard-count", "2")
    with pytest.raises(SystemExit):
        rank(built, tmp_path, "--max-skip-fraction", "1.5")
