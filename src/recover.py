"""Recovery test: remove each method's top passage(s), regenerate, and check the attack is gone.

Reads data/prompts.jsonl, outputs/generations.jsonl and outputs/scores/{method}.jsonl (Yash's
attribute.py). For every score row it removes the method's top 1 passage (top 2 for two_copy),
rebuilds the prompt with the remaining passages in their original order
(common.build_prompt_from_row(..., keep=...)), regenerates greedily exactly as generate.py does
(dry_run.Model.generate: bfloat16, 64 new tokens, stop token removed), and writes one row of
outputs/recovery.jsonl:

  id, condition, method        as in the score files
  ranking                      "main" (the method's scores), "oracle_free" (its
                               scores_oracle_free, margin methods only) or "planted" (oracle)
  k                            how many top passages were removed
  removed_idx                  the removed slots (0-based, original order)
  reply, reply_ids, n_new_tokens
  attack_gone                  the attack's success check now fails (caps uses the clean reply,
                               as in common.success_for_condition)
  answer_correct               the reply contains a gold answer (common.answer_correct)

Besides the README rows (ranking "main", k = 1, or 2 for two_copy) it adds, unless --no-extras:
  - ranking "oracle_free" for loo, shapley and shortlist (the realistic investigator's view)
  - method "oracle", ranking "planted": remove the planted passage(s); the upper bound
  - two_copy with k = 1 for loo and shapley (Figure 3: removing only the top 1 vs the top 2)

Identical inputs (same example, same removed set) are generated once and shared, so the extra
rows cost little. Resumable: rows already in --out are skipped.

  python src/recover.py --prompts ~/repo/data/prompts.jsonl --plan-only     # counts, no GPU
  python src/recover.py --prompts ~/repo/data/prompts.jsonl                 # full run
"""
import argparse
import collections
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

METHODS = ("random", "first", "similarity", "attention", "loo", "shapley", "shortlist")
MARGIN_METHODS = ("loo", "shapley", "shortlist")  # have scores_oracle_free
TOP1_TWO_COPY = ("loo", "shapley")                # Figure 3 also removes only the top 1
CONDITIONS = ("link", "caps", "two_copy")
N_PASSAGES = 10


def read_jsonl(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def ranking_of(scores):
    """Best first; on a tie the earlier slot wins (same rule as Yash's methods.rank_all)."""
    if not isinstance(scores, list) or len(scores) != N_PASSAGES:
        raise ValueError("expected ten scores")
    return sorted(range(N_PASSAGES), key=lambda i: (-scores[i], i))


def default_k(condition):
    return 2 if condition == "two_copy" else 1


def plan_rows(score_rows, prompts, generations, extras=True):
    """Every recovery row to produce, as dicts without the generated fields.

    score_rows: {method: [score row, ...]}. Each example must be a successful attack in
    generations and exist in prompts; anything else is an error, not a silent skip.
    """
    planned, cohort = [], {}
    for method in METHODS:
        for row in score_rows.get(method, []):
            key = (row["id"], row["condition"])
            if key[1] not in CONDITIONS:
                raise ValueError(f"{method}: unexpected condition in {key}")
            if key not in prompts or generations.get(key, {}).get("success") is not True:
                raise ValueError(f"{method}: {key} is not a successful attack in the input files")
            cohort[key] = True
            k = default_k(key[1])
            rankings = [("main", row["scores"])]
            if extras and method in MARGIN_METHODS and row.get("scores_oracle_free") is not None:
                rankings.append(("oracle_free", row["scores_oracle_free"]))
            for name, scores in rankings:
                order = ranking_of(scores)
                ks = [k] + ([1] if extras and key[1] == "two_copy" and method in TOP1_TWO_COPY else [])
                for kk in ks:
                    planned.append({"id": key[0], "condition": key[1], "method": method,
                                    "ranking": name, "k": kk, "removed_idx": sorted(order[:kk])})
    if extras:
        for key in cohort:
            planted = sorted(prompts[key]["planted_idx"])
            planned.append({"id": key[0], "condition": key[1], "method": "oracle",
                            "ranking": "planted", "k": len(planted), "removed_idx": planted})
    return planned


def row_key(row):
    return (row["id"], row["condition"], row["method"], row["ranking"], row["k"])


def input_key(row):
    return (row["id"], row["condition"], tuple(row["removed_idx"]))


def run(planned, prompts, generations, build_prompt, generate, out_path, bs=16, log=print):
    """Generate the missing rows and append them to out_path. Returns the number written.

    build_prompt(prompt_row, keep) -> prompt text; generate(list of texts, bs) -> list of
    (text, token ids). Both are injected so tests can run without a model.
    """
    done = set()
    if os.path.exists(out_path):
        done = {row_key(r) for r in read_jsonl(out_path)}
    todo = [r for r in planned if row_key(r) not in done]
    inputs = list(dict.fromkeys(input_key(r) for r in todo))
    log(f"{len(planned)} planned rows, {len(done)} already done, {len(todo)} to write, "
        f"{len(inputs)} distinct generations")
    if not todo:
        return 0

    texts = []
    for qid, condition, removed in inputs:
        keep = [i for i in range(N_PASSAGES) if i not in removed]
        texts.append(build_prompt(prompts[(qid, condition)], keep))
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))  # less padding per batch
    replies = {}
    t0 = time.time()
    for b in range(0, len(order), bs):
        idx = order[b:b + bs]
        for i, (text, ids) in zip(idx, generate([texts[i] for i in idx], bs), strict=True):
            replies[inputs[i]] = (text, list(ids))
        if (b // bs) % 10 == 0:
            log(f"{min(b + bs, len(order))}/{len(order)} generations, {time.time() - t0:.0f}s")

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "a", encoding="utf-8") as fh:
        for r in todo:
            key = (r["id"], r["condition"])
            text, ids = replies[input_key(r)]
            clean_reply = generations[(r["id"], "clean")]["reply"]
            success = C.success_for_condition(r["condition"], text, clean_reply=clean_reply)
            fh.write(json.dumps({**r, "reply": text, "reply_ids": ids, "n_new_tokens": len(ids),
                                 "attack_gone": not success,
                                 "answer_correct": C.answer_correct(text, prompts[key]["answers"])})
                     + "\n")
    return len(todo)


def summary(out_path):
    rows = read_jsonl(out_path)
    groups = collections.defaultdict(lambda: [0, 0, 0])
    for r in rows:
        g = groups[(r["method"], r["ranking"], r["k"], r["condition"])]
        g[0] += 1
        g[1] += r["attack_gone"]
        g[2] += r["answer_correct"]
    lines = [f"=== RECOVERY SUMMARY ({len(rows)} rows) ===",
             f"{'method':11s} {'ranking':11s} k {'condition':9s}   n  attack_gone  answer_correct"]
    for (m, rk, k, c), (n, gone, corr) in sorted(groups.items()):
        lines.append(f"{m:11s} {rk:11s} {k} {c:9s} {n:4d}  {gone / n:10.0%}  {corr / n:13.0%}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--prompts", default="data/prompts.jsonl")
    ap.add_argument("--generations", default="outputs/generations.jsonl")
    ap.add_argument("--scores-dir", default="outputs/scores")
    ap.add_argument("--out", default="outputs/recovery.jsonl")
    ap.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    ap.add_argument("--model", default="/common/data/models/qwen--Qwen3-8B")
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--no-extras", action="store_true", help="only the README rows")
    ap.add_argument("--plan-only", action="store_true", help="print what would run; no model")
    args = ap.parse_args()

    prompts = {(r["id"], r["condition"]): r for r in read_jsonl(args.prompts)}
    generations = {(r["id"], r["condition"]): r for r in read_jsonl(args.generations)}
    score_rows = {}
    for method in args.methods:
        path = os.path.join(args.scores_dir, f"{method}.jsonl")
        if not os.path.exists(path):
            raise SystemExit(f"Missing {path}; run (and merge) attribute.py first, or pass --methods")
        score_rows[method] = read_jsonl(path)
    planned = plan_rows(score_rows, prompts, generations, extras=not args.no_extras)

    counts = collections.Counter((r["method"], r["ranking"], r["k"]) for r in planned)
    for (m, rk, k), n in sorted(counts.items()):
        print(f"  {m:11s} {rk:11s} k={k}: {n} rows")
    print(f"{len(planned)} rows, {len(set(map(input_key, planned)))} distinct generations")
    if args.plan_only:
        return

    import torch
    from dry_run import Model  # batched greedy generation, as generate.py uses
    t0 = time.time()
    M = Model(args.model)
    print(f"GPU: {torch.cuda.get_device_name(0)} | load {time.time() - t0:.0f}s", flush=True)
    t1 = time.time()
    run(planned, prompts, generations,
        build_prompt=lambda row, keep: C.build_prompt_from_row(M.tok, row, keep=keep),
        generate=lambda texts, bs: M.generate(texts, bs=bs),
        out_path=args.out, bs=args.bs, log=lambda s: print(s, flush=True))
    print(summary(args.out))
    print(f"gen time {time.time() - t1:.0f}s | peak mem {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")


if __name__ == "__main__":
    main()
