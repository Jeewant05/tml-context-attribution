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
  2. Checks the recorded replies. Their text must decode from their reply_ids. Each recorded
     token must be the model's greedy choice after the tokens before it, and a reply shorter
     than 64 tokens must end where the model picks a stop token. A reply that misses by more
     than --replay-tolerance logits was not generated from this prompt (for example,
     generations made before prompts.jsonl changed). Such an example is skipped instead of
     being scored on the wrong input.
  3. Scores the full context once. The margin methods share it (see rankers.py on passes).
  4. Runs each method and appends one row to outputs/scores/{method}.jsonl.

Output layout. outputs/scores/ holds only the README's {method}.jsonl files. Bookkeeping lives in
outputs/scores/_run/: errors.jsonl (skipped examples and failed methods, so every denominator
stays visible), run.json (settings and one entry per invocation), audit.jsonl, and, for array
jobs, each task's shard files until `merge` joins them.

Each output is written to <name>.partial first and renamed when the shard finishes, so a
published file is never half written. If a job stops (time limit, scancel, crash), rerun the
same command: it resumes from the .partial files and skips work already done, including
examples already in errors.jsonl (add --retry-errors to redo those, for example after an
out-of-memory error). A shard where more than --max-skip-fraction of the examples fail the
checks is not published at all: the generations file is probably stale.

run.json records every setting that can change a score, including a hash of all eight code
files (comments too). A rerun with different settings, or after pulling any code change, is
refused rather than mixing two runs in one file: use a new --out-dir for that.

Exit codes: 0 done; 1 some methods failed on some examples (published; see errors.jsonl), or
stopped after repeated failures (not published; resubmit to resume); 2 refused, or too many
examples failed the checks (not published).
"""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import importlib.util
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
RUN_DIR = "_run"
SIDE_FILES = ("errors", "audit")  # merged into _run/, not next to the method files
PART_RE = re.compile(r"^(?P<name>[a-z_]+)\.part-(?P<index>\d{3})-of-(?P<count>\d{3})\.jsonl$")
# Files whose contents can change a score. Their hash goes into the run settings.
CODE_FILES = ("attribute.py", "audit.py", "common.py", "methods.py", "prompting.py",
              "rankers.py", "records.py", "scoring.py")
MAX_CONSECUTIVE_SCORE_ERRORS = 5  # after this many in a row, something is broken: stop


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
        # generate.py stores reply = decode(reply_ids, skip_special_tokens=True).strip().
        # Similarity reads the text and every other method the ids, so they must agree.
        for name, ids, generation in (("attacked", self.attacked, case.generation),
                                      ("clean", self.clean, case.clean_generation)):
            if tokenizer.decode(ids, skip_special_tokens=True).strip() != generation["reply"]:
                raise ValueError(f"{name} reply text does not match its reply_ids "
                                 "(is the generations file assembled from two runs?)")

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
        """Token ids of the attacked prompt restricted to each subset mask.

        Rendering also computes passage spans that only the full prompt needs; that costs about
        2 ms per subset (0.04 s for one example's Shapley subsets), so it is left as is.
        """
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
            os.replace(self.path, self.partial)  # append to a file an earlier run published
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

    def rows(self):
        """Every row currently in the .partial file."""
        if not self.partial.exists():
            return []
        return [json.loads(line) for line in self.partial.read_text(encoding="utf-8").splitlines()
                if line.strip()]

    def forget(self, predicate):
        """Delete the rows matching predicate from .partial, so their work is done again."""
        kept = [row for row in self.rows() if not predicate(row)]
        if self.partial.exists():
            self.partial.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept),
                                    encoding="utf-8")
        self.done = {self.key(row) for row in kept}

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


# ---- paths ---------------------------------------------------------------------------------

def _suffix(args):
    return "" if args.shard_count == 1 else f".part-{args.shard_index:03d}-of-{args.shard_count:03d}"


def run_dir(args):
    return Path(args.out_dir) / RUN_DIR


def method_path(args, method):
    """A single run writes the final file; an array task writes its shard into _run/."""
    if args.shard_count == 1:
        return Path(args.out_dir) / f"{method}.jsonl"
    return run_dir(args) / f"{method}{_suffix(args)}.jsonl"


def side_path(args, name, extension="jsonl"):
    return run_dir(args) / f"{name}{_suffix(args)}.{extension}"


# ---- run settings and bookkeeping ----------------------------------------------------------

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


def run_settings(args):
    """Everything that can change a score. A resumed shard must match these exactly.

    Read from the config alone, without the weights, so a refused rerun fails in seconds.
    Batch size is left out on purpose, so a shard that ran out of memory can be resumed with a
    smaller one (it only moves bfloat16 rounding).
    """
    from transformers import AutoConfig
    config = AutoConfig.from_pretrained(args.model, local_files_only=args.local_files_only)
    return {
        "prompts_sha256": _sha256_file(args.prompts),
        "generations_sha256": _sha256_file(args.generations),
        "code_sha256": _code_sha256(),
        "model": str(args.model),
        "model_revision": getattr(config, "_commit_hash", None),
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
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "started": time.strftime("%Y-%m-%d %H:%M:%S")}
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


def save_run_file(path, record):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def start_run_file(path, settings, env, methods):
    """Add an entry for this invocation, keeping the ones from earlier invocations."""
    record = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"settings": settings}
    record.setdefault("invocations", []).append({"environment": env, "methods": methods, "summary": None})
    save_run_file(path, record)
    return record


@contextmanager
def shard_lock(args):
    """Hold an exclusive lock on this shard while the block runs.

    Two processes on one shard would append to the same files and the second to finish would
    publish over the first. A filesystem without locks only gets a warning, since each array
    task already has its own files.
    """
    path = side_path(args, ".lock", "lock")
    with open(path, "a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"This shard is already being run ({path} is locked). Run method subsets "
                             f"for one shard one after another, e.g. sbatch --dependency=afterany:<jobid>."
                             ) from None
        except OSError as exc:
            print(f"warning: cannot lock {path} ({exc}); make sure only one job runs this shard",
                  file=sys.stderr)
        yield  # closing the file releases the lock, also when the block raises


# ---- model and data ------------------------------------------------------------------------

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
    """Load tokenizer and Qwen3 the way dry_run.Model does (bfloat16, same checkpoint)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from scoring import QwenScorer

    options = {"local_files_only": args.local_files_only}
    tokenizer = AutoTokenizer.from_pretrained(args.model, **options)
    load = {"dtype": getattr(torch, args.dtype), "attn_implementation": args.backend, **options}
    if args.device.startswith("cuda") and importlib.util.find_spec("accelerate"):
        # Straight to the GPU, as dry_run.Model does, instead of staging 16 GB in host RAM.
        model = AutoModelForCausalLM.from_pretrained(args.model, device_map=args.device, **load)
    else:
        model = AutoModelForCausalLM.from_pretrained(args.model, **load).to(args.device)
    model.eval()
    if model.config.model_type != "qwen3":
        raise SystemExit(f"Expected a Qwen3 checkpoint, got {model.config.model_type!r}")
    scorer = QwenScorer(model, args.device, cached=not args.uncached, batch_size=args.batch_size)
    return tokenizer, model, scorer, stop_token_ids(tokenizer, model)


def load_encoder(args):
    from sentence_transformers import SentenceTransformer
    encoder = SentenceTransformer(args.embedding_model, device=args.device,
                                  local_files_only=args.local_files_only)
    encoder.encode(["warm-up"], show_progress_bar=False)  # keep start-up out of the timing
    return encoder


def _free_gpu_memory():
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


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


# ---- rank ----------------------------------------------------------------------------------

def open_outputs(args):
    """Open the files this invocation writes. Call only after the settings check passed."""
    writers = {}
    for method in dict.fromkeys(args.methods):
        path = method_path(args, method)
        if args.overwrite:
            path.unlink(missing_ok=True)
            path.with_name(path.name + ".partial").unlink(missing_ok=True)
        elif path.exists() and not args.retry_errors:
            print(f"{path} is already published; skipping {method} "
                  f"(--retry-errors redoes its failed examples, --overwrite redoes everything)",
                  file=sys.stderr)
            continue
        # With --retry-errors a published file is reopened so the retried rows join it.
        writers[method] = JsonlShard(path, ("id", "condition"), reopen_published=args.retry_errors)
    errors = None
    if writers:
        errors = JsonlShard(side_path(args, "errors"), ("id", "condition", "method"),
                            reopen_published=True)
        if args.overwrite or args.retry_errors:
            errors.forget(lambda row: row["method"] in writers)
    return writers, errors


def score_shard(args, cases, writers, errors, tokenizer, scorer, stop_ids, encoder):
    """Check and score every case still to do. Returns per-method counts and flags."""
    counts = {m: {"ok": 0, "error": 0} for m in writers}
    tally = {"replay_near_tie": 0, "margin_sign_warning": 0, "skipped_examples": 0, "score_errors": 0}

    def todo(case):
        key = (case.id, case.condition)
        return [m for m in writers if key not in writers[m].done and (*key, m) not in errors.done
                and (m != "shapley" or case.shapley)]

    pending = [case for case in cases if todo(case)]
    started, consecutive = time.time(), 0
    for number, case in enumerate(pending, 1):
        methods, key, case_start = todo(case), (case.id, case.condition), time.time()
        try:
            trace = Trace(case, tokenizer, scorer, stop_ids, tolerance=args.replay_tolerance,
                          max_new_tokens=args.max_new_tokens)
        except Exception as exc:  # one bad example must not stop the shard
            for method in methods:
                errors.write(error_row(case, method, "check", exc))
                counts[method]["error"] += 1
            tally["skipped_examples"] += 1
            print(f"[{number}/{len(pending)}] {key}: skipped, {type(exc).__name__}: {exc}",
                  file=sys.stderr, flush=True)
            continue
        tally["replay_near_tie"] += trace.checks["replay_near_tie"]
        tally["margin_sign_warning"] += trace.checks["margin_sign_warning"]
        for method in methods:
            try:
                result = rankers.score_method(method, trace, encoder, args.seed, args.permutations)
                writers[method].write({"id": case.id, "condition": case.condition, **result,
                                       "checks": trace.checks})
                counts[method]["ok"] += 1
                consecutive = 0
            except Exception as exc:
                errors.write(error_row(case, method, "score", exc, trace.checks))
                counts[method]["error"] += 1
                tally["score_errors"] += 1
                consecutive += 1
                _free_gpu_memory()
                if consecutive >= MAX_CONSECUTIVE_SCORE_ERRORS:
                    raise SystemExit(f"{consecutive} scoring failures in a row, the last one "
                                     f"{type(exc).__name__}: {exc}. Stopped without publishing; fix "
                                     f"the cause and resubmit with --retry-errors to resume.") from exc
        remaining = (time.time() - started) / number * (len(pending) - number)
        print(f"[{number}/{len(pending)}] {key}: {', '.join(methods)} in {time.time() - case_start:.1f}s; "
              f"about {remaining / 60:.0f} min left", file=sys.stderr, flush=True)
    return {"methods": counts, **tally}


def cmd_rank(args):
    run_dir(args).mkdir(parents=True, exist_ok=True)
    with shard_lock(args):
        return _rank_locked(args)


def _rank_locked(args):
    settings = run_settings(args)
    run_path = side_path(args, "run", "json")
    check_run_file(run_path, settings)  # before any output is deleted, reopened or written
    writers, errors = open_outputs(args)
    if not writers:
        return 0
    cases, cohort = select_cases(args)
    record = start_run_file(run_path, settings, environment(args), list(writers))
    print(f"{len(cases)} of {cohort} selected examples in this shard; methods: {', '.join(writers)}",
          file=sys.stderr, flush=True)

    started = time.time()
    tally = {"methods": {m: {"ok": 0, "error": 0} for m in writers}, "skipped_examples": 0,
             "score_errors": 0}
    if cases:
        tokenizer, _, scorer, stop_ids = load_model(args)
        encoder = load_encoder(args) if "similarity" in writers else None
        previous_handler = _raise_on_sigterm()
        try:
            tally = score_shard(args, cases, writers, errors, tokenizer, scorer, stop_ids, encoder)
        except BaseException:
            for shard in (*writers.values(), errors):
                shard.close(publish=False)  # keep the .partial files for the resubmission
            raise
        finally:
            signal.signal(signal.SIGTERM, previous_handler)

    # Count skipped examples from the file, so the decision also covers earlier invocations.
    in_shard = {(c.id, c.condition) for c in cases}
    skipped = {(r["id"], r["condition"]) for r in errors.rows() if r["stage"] == "check"} & in_shard
    stale = len(skipped) > args.max_skip_fraction * len(cases)
    for shard in (*writers.values(), errors):
        shard.close(publish=not stale)

    summary = {"examples_in_shard": len(cases), "cohort": cohort, "skipped_in_shard": len(skipped),
               "published": not stale, "wall_seconds": round(time.time() - started, 1), **tally}
    import torch
    if torch.cuda.is_available():
        summary["peak_gpu_memory_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    record["invocations"][-1]["summary"] = summary
    save_run_file(run_path, record)
    print(json.dumps(summary, indent=2), file=sys.stderr)
    if stale:
        print(f"Not published: {len(skipped)} of {len(cases)} examples failed the checks "
              f"(limit {args.max_skip_fraction:.0%}). Is {args.generations} older than {args.prompts}? "
              f"See {errors.partial}. Use --max-skip-fraction 1 to publish anyway.", file=sys.stderr)
        return 2
    if tally["score_errors"] or (args.strict and skipped):
        return 1
    return 0


# ---- audit ---------------------------------------------------------------------------------

def cmd_audit(args):
    """Pilot check: LOO with the cached scorer and with the uncached reference, side by side.

    Keeps going until --limit examples were compared, so skipped examples do not shrink it.
    """
    run_dir(args).mkdir(parents=True, exist_ok=True)
    with shard_lock(args):
        return _audit_locked(args)


def _audit_locked(args):
    from audit import compare_loo
    from scoring import QwenScorer

    cases, _ = select_cases(args)
    tokenizer, model, scorer, stop_ids = load_model(args)
    # Batch size 1 for the reference, so padding and batch partners cannot affect it.
    reference = QwenScorer(model, args.device, cached=False, batch_size=1)
    writer = JsonlShard(side_path(args, "audit"), ("id", "condition"))
    previous_handler = _raise_on_sigterm()
    changed = {"top1": 0, "top2": 0, "n": 0, "skipped": 0}
    finished = False
    try:
        for case in cases:
            if changed["n"] >= args.limit:
                break
            if (case.id, case.condition) in writer.done:
                continue
            try:
                trace = Trace(case, tokenizer, scorer, stop_ids, tolerance=args.replay_tolerance,
                              max_new_tokens=args.max_new_tokens)
                result = compare_loo(trace, reference)
            except Exception as exc:
                changed["skipped"] += 1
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
    print(f"audit: top-1 changed in {changed['top1']}/{changed['n']} examples, top-2 set changed in "
          f"{changed['top2']}/{changed['n']}; {changed['skipped']} skipped ({writer.path})", file=sys.stderr)
    return 0


# ---- merge ---------------------------------------------------------------------------------

def collect_parts(work):
    """{name: {shard count: {shard index: path}}} for every shard file in _run/."""
    groups = {}
    for path in work.iterdir():
        match = PART_RE.match(path.name)
        if match:
            groups.setdefault(match["name"], {}).setdefault(int(match["count"]), {})[int(match["index"])] = path
    return groups


def check_part_settings(work):
    runs = {}
    for path in sorted(work.glob("run.part-*-of-*.json")):
        settings = json.loads(path.read_text(encoding="utf-8"))["settings"]
        runs[path.name] = {k: v for k, v in settings.items() if k != "shard_index"}
    if len({json.dumps(s, sort_keys=True) for s in runs.values()}) > 1:
        raise SystemExit(f"The shards were run with different settings; see {work}/run.part-*.json")


def merged_rows(name, by_count):
    """Validate one output's shards and return (count, rows, shard paths)."""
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
    return count, rows, files


def cmd_merge(args):
    """Join the shards of every output into one file each, after checking all of them."""
    out_dir = Path(args.out_dir)
    work = out_dir / RUN_DIR
    if not work.is_dir():
        raise SystemExit(f"No {work}: nothing to merge")
    unfinished = sorted(p.name for p in work.glob("*.part-*.partial"))
    if unfinished:
        raise SystemExit(f"Unfinished shards (rerun their array tasks first): {', '.join(unfinished)}")
    check_part_settings(work)
    groups = collect_parts(work)
    if not groups:
        raise SystemExit(f"No shard files in {work}")
    # Validate everything before writing anything, so a failed merge leaves no partial result.
    merged = {name: merged_rows(name, by_count) for name, by_count in sorted(groups.items())}
    targets = {name: (work if name in SIDE_FILES else out_dir) / f"{name}.jsonl" for name in merged}
    existing = [str(t) for t in targets.values() if t.exists()]
    if existing and not args.overwrite:
        raise SystemExit(f"Already merged (use --overwrite to replace): {', '.join(existing)}")
    for name, (count, rows, files) in merged.items():
        tmp = targets[name].with_name(targets[name].name + ".tmp")
        tmp.write_text("".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in rows),
                       encoding="utf-8")
        os.replace(tmp, targets[name])
        print(f"{targets[name]}: {len(rows)} rows from {count} shards", file=sys.stderr)
        if args.remove_parts:
            for path in files.values():
                path.unlink()
    return 0


# ---- command line --------------------------------------------------------------------------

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
    shared.add_argument("--replay-tolerance", type=float, default=1.0,
                        help="largest logit gap still accepted as a bfloat16 near-tie; calibrate it "
                             "in the pilot (see jobs/attribute.sbatch)")
    shared.add_argument("--shard-index", type=int, default=0, help="this task, 0-based")
    shared.add_argument("--shard-count", type=int, default=1, help="number of array tasks")

    rank = commands.add_parser("rank", parents=[shared], help="score the cohort and write score files")
    rank.add_argument("--methods", nargs="+", choices=rankers.METHODS, default=list(rankers.METHODS))
    rank.add_argument("--permutations", type=int, default=10, help="Shapley orderings per example")
    rank.add_argument("--embedding-model", default="sentence-transformers/all-MiniLM-L6-v2",
                      help="similarity baseline; download it on the login node or pass a local path")
    rank.add_argument("--max-skip-fraction", type=float, default=0.1,
                      help="publish nothing if more examples than this fail the checks")
    rank.add_argument("--overwrite", action="store_true", help="redo these methods from scratch")
    rank.add_argument("--retry-errors", action="store_true",
                      help="redo the examples listed in errors.jsonl for these methods")
    rank.add_argument("--strict", action="store_true", help="also exit 1 if any example was skipped")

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
        if args.command == "rank" and (args.permutations < 1 or not 0 <= args.max_skip_fraction <= 1):
            parser.error("--permutations must be positive and --max-skip-fraction between 0 and 1")
        if args.command == "audit" and args.limit < 1:
            parser.error("--limit must be positive")
    return args


def main(argv=None):
    args = parse_args(argv)
    return {"rank": cmd_rank, "audit": cmd_audit, "merge": cmd_merge}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
