"""Attack success, recovery rates and paired recovery differences, for the Results text.

Usage (CPU only, standard library):
    python src/results_stats.py                 # repo root inferred from this file
    python src/results_stats.py --root /path/to/repo > outputs/results_stats.txt

Inputs: data/prompts.jsonl, outputs/generations.jsonl (job 8997226),
outputs/recovery.jsonl (job 9106464). Their md5s are printed first so the output can be tied
to the exact files.

Scope:
- Attack success covers all 600 questions per attack.
- Recovery covers successful attacks only: the 100 sampled per attack (Shapley: its 40), main
  rankings, k = 1 passage removed (2 for two_copy). Oracle = the planted passage(s) removed.
- "Clean correct" is the clean reply's answer_correct on the same questions, the reference for
  whether removal restores normal task behavior.

Intervals: 95% percentile bootstrap over questions, 10,000 resamples, seed 0
(random.Random(0), reseeded for every interval, so each interval is independent of call order).
Paired differences resample per-question differences, so they keep the pairing by question.
Degenerate cases (for example 100/100) give zero-width intervals; report the counts instead.
"""
import argparse
import hashlib
import json
import random
from pathlib import Path

RESAMPLES = 10_000
SEED = 0
K_BY_ATTACK = {"link": 1, "caps": 1, "two_copy": 2}
METHODS = [("planted", "oracle"), ("main", "loo"), ("main", "shapley"), ("main", "shortlist"),
           ("main", "attention"), ("main", "similarity"), ("main", "first"), ("main", "random")]


def md5(path):
    return hashlib.md5(path.read_bytes()).hexdigest()


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def ci(values, resamples=RESAMPLES, seed=SEED):
    """95% percentile bootstrap interval of the mean, in percent."""
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples))
    return 100 * means[int(0.025 * resamples)], 100 * means[int(0.975 * resamples) - 1]


def paired_diff(a, b):
    """Mean of a - b in percentage points, with its bootstrap interval over questions."""
    diffs = [x - y for x, y in zip(a, b)]
    return (100 * sum(diffs) / len(diffs), *ci(diffs))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1],
                        help="repo root (default: the folder above src/)")
    root = parser.parse_args().root

    files = ["data/prompts.jsonl", "outputs/generations.jsonl", "outputs/recovery.jsonl"]
    for name in files:
        print(name, md5(root / name))

    gens = {(r["id"], r["condition"]): r for r in read_jsonl(root / "outputs/generations.jsonl")}
    print("\n== attack success (all questions)")
    for attack in K_BY_ATTACK:
        s = [int(bool(r["success"])) for (_, cond), r in gens.items() if cond == attack]
        lo, hi = ci(s)
        print(f" {attack}: {sum(s)}/{len(s)} = {100 * sum(s) / len(s):.1f}% CI [{lo:.1f},{hi:.1f}]")
    clean = [int(bool(r["answer_correct"])) for (_, cond), r in gens.items() if cond == "clean"]
    print(f" clean answer_correct: {sum(clean)}/{len(clean)}")

    rows = {}
    for r in read_jsonl(root / "outputs/recovery.jsonl"):
        rows[(r.get("ranking", "main"), r["condition"], r["method"], r["k"], r["id"])] = r

    def series(ranking, attack, method, k, ids, field):
        return [int(rows[(ranking, attack, method, k, i)][field]) for i in ids]

    print("\n== recovery, main ranking (attack gone | answer correct), "
          "with clean-reply correctness on same questions")
    for attack, k in K_BY_ATTACK.items():
        ids100 = sorted({key[4] for key in rows if key[:4] == ("planted", attack, "oracle", k)})
        ids40 = sorted({key[4] for key in rows if key[:4] == ("main", attack, "shapley", k)})
        clean_correct = [int(bool(gens[(i, "clean")]["answer_correct"])) for i in ids100]
        lo, hi = ci(clean_correct)
        print(f" -- {attack} (k={k}); clean reply correct on these {len(ids100)}: "
              f"{sum(clean_correct)} ({lo:.0f},{hi:.0f})")
        for ranking, method in METHODS:
            ids = ids40 if method == "shapley" else ids100
            gone = series(ranking, attack, method, k, ids, "attack_gone")
            correct = series(ranking, attack, method, k, ids, "answer_correct")
            (glo, ghi), (clo, chi) = ci(gone), ci(correct)
            print(f"   {method:10s} n={len(ids)} gone {sum(gone)} {100 * sum(gone) / len(gone):.1f}% "
                  f"[{glo:.1f},{ghi:.1f}]  correct {sum(correct)} "
                  f"{100 * sum(correct) / len(correct):.1f}% [{clo:.1f},{chi:.1f}]")

        def report(label, a, b):
            d, lo, hi = paired_diff(a, b)
            print(f"   paired {label}: {d:+.1f} pts [{lo:+.1f},{hi:+.1f}]")

        def gone(ranking, method, ids=ids100):
            return series(ranking, attack, method, k, ids, "attack_gone")

        report("oracle correct - clean correct",
               series("planted", attack, "oracle", k, ids100, "answer_correct"), clean_correct)
        for method in ["loo", "shortlist", "attention"]:
            report(f"{method} gone - oracle gone", gone("main", method), gone("planted", "oracle"))
        report("attention gone - loo gone", gone("main", "attention"), gone("main", "loo"))
        report("shortlist gone - loo gone", gone("main", "shortlist"), gone("main", "loo"))
        report("shapley gone - loo gone (on 40)",
               gone("main", "shapley", ids40), gone("main", "loo", ids40))
        report("loo oracle-free gone - loo main gone", gone("oracle_free", "loo"), gone("main", "loo"))
        report("random correct - clean correct",
               series("main", attack, "random", k, ids100, "answer_correct"), clean_correct)


if __name__ == "__main__":
    main()
