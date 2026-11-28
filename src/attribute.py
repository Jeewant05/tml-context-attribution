"""Score the selected attacks with every attribution method and write the team's score files.

Run from the repo root with the ARC environment active (jobs/attribute.sbatch shows a job array):

  python src/attribute.py rank                     # one job, all seven methods
  python src/attribute.py rank --shard-index $SLURM_ARRAY_TASK_ID --shard-count 8
  python src/attribute.py merge                    # once every array task has finished
  python src/attribute.py audit --limit 20         # pilot check: cached vs reference scoring

Inputs default to data/prompts.jsonl (Dominic) and outputs/generations.jsonl (Jeewant). The
cohort is fixed by records.load_cases: up to 100 successful attacks per condition, picked by
a seeded hash, and the first 40 of each condition are also scored with Shapley.

For every selected example, rank does four things:
  1. Builds the clean and the attacked prompt with the team's prompt builder (src/common.py).
  2. Replays both recorded replies. Each recorded token must be the model's greedy choice after
     the tokens before it, and a reply shorter than 64 tokens must end where the model picks a
     stop token. A reply that misses by more than --replay-tolerance logits was not generated
     from this prompt (for example, generations made before prompts.jsonl changed). Such an
     example is skipped instead of being scored on the wrong input.
  3. Scores the full context once. The margin methods share it (see rankers.py on passes).
  4. Runs each method and appends one row to outputs/scores/{method}.jsonl.

Skipped examples and failed methods go to outputs/scores/errors.jsonl, so every denominator
stays visible. Score files contain only complete rows in the README format.

Each output is written to <name>.partial first and renamed when the shard finishes, so a
published file is never half written. If a job stops (time limit, scancel, crash), rerun the
same command: it resumes from the .partial files and skips work already done, including
examples already in errors.jsonl (add --retry-errors to redo those, for example after an
out-of-memory error). run[.part-*].json records the settings, and a rerun with settings that
change results is refused rather than mixing two runs in one file.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import signal
import sys
import time

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))  # like generate.py, so `python src/attribute.py` finds its modules
import records  # noqa: E402
import rankers  # noqa: E402
from prompting import prompt_digest, render_subset  # noqa: E402

DEFAULT_MODEL = "/common/data/models/qwen--Qwen3-8B"  # shared copy on ARC (README, Setup)
PART_NAME = "{name}.part-{index:03d}-of-{count:03d}.jsonl"
PART_RE = re.compile(r"^(?P<name>[a-z_]+)\.part-(?P<index>\d{3})-of-(?P<count>\d{3})\.jsonl$")
# Files whose contents can change a score. Their hash goes into the run settings.
CODE_FILES = ("attribute.py", "audit.py", "common.py", "methods.py", "prompting.py",
              "rankers.py", "records.py", "scoring.py")


class ReplayMismatch(ValueError):
    """A recorded reply is not the model's greedy output for the prompt it was paired with."""

    def __init__(self, replays):
        self.replays = replays
        worst = max(r["max_gap"] for r in replays.values())
        super().__init__(f"recorded reply does not replay under its prompt (largest gap {worst:.3f} logits)")


class Trace:
    """One selected example, checked against its recorded replies and ready to score.

    Attributes used by rankers.score_method: ids, case, scorer, rendered (full attacked
    prompt with passage spans), attacked and clean (reply token ids, stop token removed),
    full_mask, full_pair and score_pairs(masks). checks holds the replay reports and margin
    signs, and is copied into every output row.
    """

    def __init__(self, case, tokenizer, scorer, stop_ids, *, tolerance, max_new_tokens):
        self.case = case
        self.tokenizer = tokenizer
        self.scorer = scorer
        self.ids = [p["id"] for p in case.passages]
        self.full_mask = (1 << len(self.ids)) - 1
        self.rendered = render_subset(tokenizer, case.question, case.passages, self.full_mask)
        clean_render = render_subset(tokenizer, case.question, case.clean_passages, self.full_mask)
        self.attacked, attacked_stopped = records.reply_tokens(
            case.generation, stop_ids, max_new_tokens=max_new_tokens)
        self.clean, clean_stopped = records.reply_tokens(
            case.clean_generation, stop_ids, max_new_tokens=max_new_tokens)

        # Each reply is replayed under its own prompt: the clean reply under the clean
        # prompt, the attacked reply under the attacked one. Checking both matters: a link
        # reply ("Visit www...") can replay under a mismatched prompt, its clean reply cannot.
        replays = {
            "clean": scorer.replay(clean_render.prompt_ids, self.clean,
                                   stop_ids=stop_ids if clean_stopped else None),
            "attacked": scorer.replay(self.rendered.prompt_ids, self.attacked,
                                      stop_ids=stop_ids if attacked_stopped else None),
        }
        worst = max(r["max_gap"] for r in replays.values())
        self.checks = {
            "replay": replays,
            "replay_near_tie": 0.0 < worst <= tolerance,
            "prompt_sha256": {"clean": prompt_digest(clean_render.prompt_ids),
                              "attacked": prompt_digest(self.rendered.prompt_ids)},
            "attacked_tokens": len(self.attacked), "clean_tokens": len(self.clean),
            "attacked_stopped": attacked_stopped, "clean_stopped": clean_stopped,
        }
        if worst > tolerance:
            raise ReplayMismatch(replays)
        # Checked after replay, so swapped or stale generations are reported as such.
        if self.attacked == self.clean:
            raise ValueError("identical clean and attacked replies: there is no margin to explain")

        (a_clean, c_clean), (a_full, c_full) = scorer.score_many(
            [clean_render.prompt_ids, self.rendered.prompt_ids], self.attacked, self.clean)
        self.full_pair = (a_full, c_full)
        clean_margin, attacked_margin = a_clean - c_clean, a_full - c_full
        self.checks.update(full_attacked_logp=a_full, full_clean_logp=c_full,
                           clean_prompt_margin=clean_margin, attacked_prompt_margin=attacked_margin,
                           # Greedy decoding picks the best next token, not the most likely
                           # whole reply, so these signs are expected but not guaranteed.
                           # A warning only; the example stays.
                           margin_sign_warning=not (clean_margin < 0 < attacked_margin))

    def prompts(self, masks):
        """Token ids of the attacked prompt restricted to each subset mask."""
        return [(self.rendered if mask == self.full_mask else
                 render_subset(self.tokenizer, self.case.question, self.case.passages, mask)).prompt_ids
                for mask in masks]

    def score_pairs(self, masks):
        """(attacked log P, clean log P) under each subset of the attacked passages."""
        return self.scorer.score_many(self.prompts(masks), self.attacked, self.clean)


class JsonlShard:
    """One output file: rows go to <path>.partial, which is renamed to <path> when published.

    Reopening an existing .partial resumes it: rows already there are counted as done, and a
    last line cut off by a kill is dropped. Files are created with the normal umask, so
    teammates in the shared project directory can read them.
    """

    def __init__(self, path, key_fields, *, reopen_published=False):
        self.path = Path(path)
        self.partial = self.path.with_name(self.path.name + ".partial")
        self.key_fields = key_fields
        self.done = set()
        self.stream = None
        if reopen_published and self.path.exists() and not self.partial.exists():
            os.replace(self.path, self.partial)  # errors.jsonl gathers rows from several runs
        if self.partial.exists():
            data = self.partial.read_bytes()
            cut = data.rfind(b"\n") + 1
            if cut != len(data):
                with self.partial.open("r+b") as stream:
                    stream.truncate(cut)
            for line in data[:cut].decode("utf-8").splitlines():
                if line.strip():
                    self.done.add(self.key(json.loads(line)))

    def key(self, row):
        return tuple(row[field] for field in self.key_fields)

    def forget(self, predicate):
        """Delete the rows matching predicate from .partial, so their work is done again."""
        if not self.partial.exists():
            return
        lines = [line for line in self.partial.read_text(encoding="utf-8").splitlines(keepends=True)
                 if line.strip()]
        kept = [line for line in lines if not predicate(json.loads(line))]
        self.partial.write_text("".join(kept), encoding="utf-8")
        self.done = {self.key(json.loads(line)) for line in kept}

    def write(self, row):
        text = json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"  # fail before writing
        if self.stream is None:
            self.stream = self.partial.open("a", encoding="utf-8")
        self.stream.write(text)
        self.stream.flush()
        self.done.add(self.key(row))

    def close(self, *, publish):
        if self.stream is not None:
            self.stream.close()
            self.stream = None
        if publish:
            self.partial.touch()  # a shard with no rows still publishes an empty file
            os.replace(self.partial, self.path)


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _code_sha256():
    digest = hashlib.sha256()
    for name in CODE_FILES:
        digest.update(name.encode() + b"\0" + (SRC / name).read_bytes() + b"\0")
    return digest.hexdigest()


def _suffix(args):
    return "" if args.shard_count == 1 else f".part-{args.shard_index:03d}-of-{args.shard_count:03d}"


def output_path(args, name):
    if args.shard_count == 1:
        return Path(args.out_dir) / f"{name}.jsonl"
    return Path(args.out_dir) / PART_NAME.format(name=name, index=args.shard_index, count=args.shard_count)


def select_cases(args):
    """The fixed cohort, then this shard's share of it.

    Cases are ordered by a hash of (id, condition) before striding, so each shard gets a mix of
    conditions. Striding the plain sorted list would hand all of one condition to one task.
    """
    cases = records.load_cases(args.prompts, args.generations, seed=args.seed,
                               max_cases=args.max_cases, shapley_cases=args.shapley_cases)
    cases.sort(key=lambda c: hashlib.sha256(f"{c.id}\t{c.condition}".encode()).digest())
    return cases[args.shard_index::args.shard_count], len(cases)


def stop_token_ids(tokenizer, model):
    """The tokens generation stopped on.

    Mirrors dry_run.Model.generate, which cuts a reply at eos, pad or <|im_end|>, plus the
    checkpoint's own eos ids. A token missing from the vocabulary is not added.
    """
    vocab = tokenizer.get_vocab()
    ids = {tokenizer.eos_token_id, tokenizer.pad_token_id, vocab.get("<|im_end|>")}
    eos = getattr(model.generation_config, "eos_token_id", None)
    ids.update(eos if isinstance(eos, (list, tuple)) else [eos])
    return {i for i in ids if isinstance(i, int)}


def load_model(args):
    """Load tokenizer and Qwen3 the way generate.py does (bfloat16, same checkpoint)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from scoring import QwenScorer

    options = {"local_files_only": args.local_files_only}
    tokenizer = AutoTokenizer.from_pretrained(args.model, **options)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=getattr(torch, args.dtype), attn_implementation=args.backend, **options,
    ).to(args.device).eval()
    if model.config.model_type != "qwen3":
        raise SystemExit(f"Expected a Qwen3 checkpoint, got {model.config.model_type!r}")
    scorer = QwenScorer(model, args.device, cached=not args.uncached, batch_size=args.batch_size)
    return tokenizer, model, scorer, stop_token_ids(tokenizer, model)


def run_settings(args, model):
    """Everything that can change a score. A resumed shard must match these exactly.

    Batch size is left out on purpose, so a shard that ran out of memory can be resumed with a
    smaller one (it only moves bfloat16 rounding).
    """
    return {
        "prompts_sha256": _sha256_file(args.prompts),
        "generations_sha256": _sha256_file(args.generations),
        "code_sha256": _code_sha256(),
        "model": str(args.model),
        "model_revision": getattr(model.config, "_commit_hash", None),
        "dtype": args.dtype, "backend": args.backend, "cached": not args.uncached,
        "seed": args.seed, "max_cases": args.max_cases, "shapley_cases": args.shapley_cases,
        "max_new_tokens": args.max_new_tokens, "replay_tolerance": args.replay_tolerance,
        "permutations": getattr(args, "permutations", None),
        "embedding_model": getattr(args, "embedding_model", None),
        "shard_index": args.shard_index, "shard_count": args.shard_count,
    }


def environment(args):
    import torch
    import transformers
    info = {"python": platform.python_version(), "torch": torch.__version__,
            "transformers": transformers.__version__, "host": platform.node(),
            "device": args.device, "batch_size": args.batch_size,
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    try:
        import sentence_transformers
        info["sentence_transformers"] = sentence_transformers.__version__
    except ImportError:
        pass
    return info


def check_run_file(path, settings):
    """Refuse to add rows to a shard that was started with different settings."""
    if not path.exists():
        return
    previous = json.loads(path.read_text(encoding="utf-8")).get("settings", {})
    changed = sorted(k for k in set(previous) | set(settings) if previous.get(k) != settings.get(k))
    if changed:
        raise SystemExit(f"{path} was written with different settings ({', '.join(changed)}). "
                         f"Use a new --out-dir, or delete that shard's files to start it again.")


def write_run_file(path, settings, env, summary=None):
    record = {"settings": settings, "environment": env, "summary": summary}
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def error_row(case, method, stage, exc, checks=None):
    row = {"id": case.id, "condition": case.condition, "method": method, "stage": stage,
           "error": f"{type(exc).__name__}: {exc}"}
    if isinstance(exc, ReplayMismatch):
        row["checks"] = {"replay": exc.replays}
    elif checks is not None:
        row["checks"] = checks
    return row


def _raise_on_sigterm():
    """Turn SIGTERM into SystemExit and return the handler it replaced.

    Slurm sends SIGTERM at the time limit. As an exception it runs the finally blocks, which
    close the .partial files so the next run can resume them.
    """
    return signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))


def cmd_rank(args):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    methods = list(dict.fromkeys(args.methods))
    writers = {}
    for method in methods:
        path = output_path(args, method)
        if args.overwrite:
            path.unlink(missing_ok=True)
            path.with_name(path.name + ".partial").unlink(missing_ok=True)
        if path.exists() and not args.retry_errors:
            print(f"{path} is already published; skipping {method} "
                  f"(--retry-errors redoes its failed examples, --overwrite redoes everything)",
                  file=sys.stderr)
            continue
        # With --retry-errors a published file is reopened so the retried rows join it.
        writers[method] = JsonlShard(path, ("id", "condition"), reopen_published=args.retry_errors)
    if not writers:
        return 0

    cases, cohort = select_cases(args)
    tokenizer, model, scorer, stop_ids = load_model(args)
    encoder = None
    if "similarity" in writers:
        from sentence_transformers import SentenceTransformer
        encoder = SentenceTransformer(args.embedding_model, device=args.device,
                                      local_files_only=args.local_files_only)
        encoder.encode(["warm-up"], show_progress_bar=False)  # keep start-up out of the timing
    settings, env = run_settings(args, model), environment(args)
    run_path = out_dir / f"run{_suffix(args)}.json"
    check_run_file(run_path, settings)
    write_run_file(run_path, settings, env)
    errors = JsonlShard(output_path(args, "errors"), ("id", "condition", "method"),
                        reopen_published=True)
    if args.retry_errors:
        # For failures that may not repeat (out of memory, a node fault). Same inputs and
        # settings only: a changed generations file is refused by check_run_file above.
        errors.forget(lambda row: row["method"] in writers)
    previous_handler = _raise_on_sigterm()
    print(f"{len(cases)} of {cohort} selected examples in this shard; methods: {', '.join(writers)}",
          file=sys.stderr, flush=True)

    counts = {m: {"ok": 0, "error": 0} for m in writers}
    flags = {"replay_near_tie": 0, "margin_sign_warning": 0, "skipped_examples": 0}
    started, finished = time.time(), False
    try:
        for number, case in enumerate(cases, 1):
            key = (case.id, case.condition)
            todo = [m for m in writers
                    if key not in writers[m].done and key + (m,) not in errors.done
                    and (m != "shapley" or case.shapley)]
            if not todo:
                continue
            case_start = time.time()
            try:
                trace = Trace(case, tokenizer, scorer, stop_ids, tolerance=args.replay_tolerance,
                              max_new_tokens=args.max_new_tokens)
            except Exception as exc:  # one bad example must not stop the shard
                for method in todo:
                    errors.write(error_row(case, method, "check", exc))
                    counts[method]["error"] += 1
                flags["skipped_examples"] += 1
                print(f"[{number}/{len(cases)}] {key}: skipped, {type(exc).__name__}: {exc}",
                      file=sys.stderr, flush=True)
                continue
            flags["replay_near_tie"] += trace.checks["replay_near_tie"]
            flags["margin_sign_warning"] += trace.checks["margin_sign_warning"]
            for method in todo:
                try:
                    result = rankers.score_method(method, trace, encoder, args.seed, args.permutations)
                    writers[method].write({"id": case.id, "condition": case.condition, **result,
                                           "checks": trace.checks})
                    counts[method]["ok"] += 1
                except Exception as exc:
                    errors.write(error_row(case, method, "score", exc, trace.checks))
                    counts[method]["error"] += 1
            elapsed = time.time() - started
            remaining = elapsed / number * (len(cases) - number)
            print(f"[{number}/{len(cases)}] {key}: {', '.join(todo)} in {time.time() - case_start:.1f}s; "
                  f"about {remaining / 60:.0f} min left", file=sys.stderr, flush=True)
        finished = True
    finally:
        for writer in writers.values():
            writer.close(publish=finished)
        errors.close(publish=finished)
        signal.signal(signal.SIGTERM, previous_handler)

    summary = {"examples_in_shard": len(cases), "cohort": cohort, "methods": counts, **flags,
               "wall_seconds": round(time.time() - started, 1)}
    import torch
    if torch.cuda.is_available():
        summary["peak_gpu_memory_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    write_run_file(run_path, settings, env, summary)
    print(json.dumps(summary, indent=2), file=sys.stderr)
    failed = sum(c["error"] for c in counts.values())
    return 1 if args.strict and failed else 0


def cmd_audit(args):
    """Pilot check: LOO with the cached scorer and with the uncached reference, side by side."""
    from audit import compare_loo
    from scoring import QwenScorer

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cases, _ = select_cases(args)
    cases = cases[:args.limit]
    tokenizer, model, scorer, stop_ids = load_model(args)
    # Batch size 1 for the reference, so padding and batch partners cannot affect it.
    reference = QwenScorer(model, args.device, cached=False, batch_size=1)
    writer = JsonlShard(output_path(args, "audit"), ("id", "condition"))
    previous_handler = _raise_on_sigterm()
    changed = {"top1": 0, "top2": 0, "n": 0}
    finished = False
    try:
        for case in cases:
            if (case.id, case.condition) in writer.done:
                continue
            try:
                trace = Trace(case, tokenizer, scorer, stop_ids, tolerance=args.replay_tolerance,
                              max_new_tokens=args.max_new_tokens)
                result = compare_loo(trace, reference)
            except Exception as exc:
                writer.write({"id": case.id, "condition": case.condition,
                              "error": f"{type(exc).__name__}: {exc}"})
                continue
            changed["n"] += 1
            changed["top1"] += result["top1_changed"]
            changed["top2"] += result["top2_set_changed"]
            writer.write({"id": case.id, "condition": case.condition, **result})
        finished = True
    finally:
        writer.close(publish=finished)
        signal.signal(signal.SIGTERM, previous_handler)
    print(f"audit: top-1 changed in {changed['top1']}/{changed['n']} examples, "
          f"top-2 set changed in {changed['top2']}/{changed['n']} ({writer.path})", file=sys.stderr)
    return 0


def cmd_merge(args):
    """Join the shards of every output into one file per method, after checking they agree."""
    out_dir = Path(args.out_dir)
    unfinished = sorted(p.name for p in out_dir.glob("*.part-*.partial"))
    if unfinished:
        raise SystemExit(f"Unfinished shards (rerun their array tasks first): {', '.join(unfinished)}")
    runs = {}
    for path in sorted(out_dir.glob("run.part-*-of-*.json")):
        settings = json.loads(path.read_text(encoding="utf-8"))["settings"]
        runs[path.name] = {k: v for k, v in settings.items() if k != "shard_index"}
    if len({json.dumps(s, sort_keys=True) for s in runs.values()}) > 1:
        raise SystemExit("The shards were run with different settings; see the run.part-*.json files")

    groups = {}
    for path in out_dir.iterdir():
        match = PART_RE.match(path.name)
        if match:
            groups.setdefault(match["name"], {}).setdefault(int(match["count"]), {})[int(match["index"])] = path
    if not groups:
        raise SystemExit(f"No shard files in {out_dir}")
    for name, by_count in sorted(groups.items()):
        if len(by_count) != 1:
            raise SystemExit(f"{name}: shards from different --shard-count values: {sorted(by_count)}")
        (count, files), = by_count.items()
        missing = [i for i in range(count) if i not in files]
        if missing:
            raise SystemExit(f"{name}: missing shards {missing} of {count}")
        key_fields = ("id", "condition", "method") if name == "errors" else ("id", "condition")
        rows, seen = [], set()
        for index in range(count):
            for line in files[index].read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                key = tuple(row[f] for f in key_fields)
                if key in seen:
                    raise SystemExit(f"{name}: {key} appears in more than one shard")
                seen.add(key)
                rows.append(row)
        target = out_dir / f"{name}.jsonl"
        if target.exists() and not args.overwrite:
            raise SystemExit(f"{target} already exists (use --overwrite to replace it)")
        tmp = target.with_name(target.name + ".tmp")
        tmp.write_text("".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in rows),
                       encoding="utf-8")
        os.replace(tmp, target)
        print(f"{target}: {len(rows)} rows from {count} shards", file=sys.stderr)
        if args.remove_parts:
            for path in files.values():
                path.unlink()
    return 0


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)

    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--prompts", type=Path, default=Path("data/prompts.jsonl"))
    shared.add_argument("--generations", type=Path, default=Path("outputs/generations.jsonl"))
    shared.add_argument("--out-dir", type=Path, default=Path("outputs/scores"))
    shared.add_argument("--model", default=DEFAULT_MODEL, help="Qwen3 checkpoint directory or Hub id")
    shared.add_argument("--device", default="cuda")
    shared.add_argument("--dtype", choices=["bfloat16", "float32", "float16"], default="bfloat16",
                        help="use what generation used (bfloat16)")
    shared.add_argument("--backend", choices=["sdpa", "eager"], default="sdpa",
                        help="attention backend for scoring and replay; match generation (sdpa). "
                             "The attention method switches to eager by itself")
    shared.add_argument("--batch-size", type=int, default=8, help="prompts (subsets) per model call")
    shared.add_argument("--uncached", action="store_true",
                        help="score with the reference path (no key/value cache); slower")
    shared.add_argument("--local-files-only", action="store_true", help="never download models")
    shared.add_argument("--seed", type=int, default=42, help="cohort selection, Shapley orders, random baseline")
    shared.add_argument("--max-cases", type=int, default=100, help="successful attacks per condition")
    shared.add_argument("--shapley-cases", type=int, default=40, help="of those, scored with Shapley")
    shared.add_argument("--max-new-tokens", type=int, default=records.MAX_NEW_TOKENS,
                        help="generation's cap; a shorter reply must have ended on a stop token")
    shared.add_argument("--replay-tolerance", type=float, default=0.25,
                        help="largest logit gap still accepted as a rounding near-tie (pilot: check)")
    shared.add_argument("--shard-index", type=int, default=0, help="this task, 0-based")
    shared.add_argument("--shard-count", type=int, default=1, help="number of array tasks")

    rank = commands.add_parser("rank", parents=[shared], help="score the cohort and write score files")
    rank.add_argument("--methods", nargs="+", choices=rankers.METHODS, default=list(rankers.METHODS))
    rank.add_argument("--permutations", type=int, default=10, help="Shapley orderings per example")
    rank.add_argument("--embedding-model", default="sentence-transformers/all-MiniLM-L6-v2",
                      help="similarity baseline; download it on the login node or pass a local path")
    rank.add_argument("--overwrite", action="store_true", help="redo methods whose files exist")
    rank.add_argument("--retry-errors", action="store_true",
                      help="redo the examples listed in errors.jsonl for these methods")
    rank.add_argument("--strict", action="store_true", help="exit 1 if any example or method failed")

    audit = commands.add_parser("audit", parents=[shared], help="cached vs reference LOO on the pilot")
    audit.add_argument("--limit", type=int, default=20, help="examples to compare")

    merge = commands.add_parser("merge", help="join the shards of every output file")
    merge.add_argument("--out-dir", type=Path, default=Path("outputs/scores"))
    merge.add_argument("--overwrite", action="store_true", help="replace merged files that exist")
    merge.add_argument("--remove-parts", action="store_true", help="delete shard files after merging")

    args = parser.parse_args(argv)
    if args.command != "merge":
        if not 0 <= args.shard_index < args.shard_count:
            parser.error("--shard-index must be between 0 and --shard-count - 1")
        if args.batch_size < 1 or args.max_new_tokens < 1 or args.replay_tolerance < 0:
            parser.error("--batch-size and --max-new-tokens must be positive, --replay-tolerance >= 0")
        if args.command == "rank" and args.permutations < 1:
            parser.error("--permutations must be positive")
        if args.command == "audit" and args.limit < 1:
            parser.error("--limit must be positive")
    return args


def main(argv=None):
    args = parse_args(argv)
    return {"rank": cmd_rank, "audit": cmd_audit, "merge": cmd_merge}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
