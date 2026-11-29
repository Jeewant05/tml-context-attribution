"""Make Figure 3 and summarize attention top-three recall from the team's JSONL files."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


METHODS = ("loo", "shapley")
LABELS = {"loo": "LOO", "shapley": "Shapley"}
CONDITIONS = ("link", "caps", "two_copy")


def read_rows(path):
    with Path(path).open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        raise ValueError("expected a JSON object")
                except ValueError as exc:
                    raise ValueError(f"{path}:{line_number}: {exc}") from exc
                yield row


def row_key(row):
    qid, condition = row["id"], row["condition"]
    if not isinstance(qid, str) or not qid or condition not in (*CONDITIONS, "clean"):
        raise ValueError(f"Invalid question ID or condition: {(qid, condition)}")
    return qid, condition


def valid_slots(slots):
    return (isinstance(slots, list)
            and all(type(i) is int and 0 <= i < 10 for i in slots)
            and len(set(slots)) == len(slots))


def index_labels(rows):
    labels = {}
    for row in rows:
        key = row_key(row)
        planted = row["planted_idx"]
        expected = {"clean": 0, "link": 1, "caps": 1, "two_copy": 2}[key[1]]
        if key in labels:
            raise ValueError(f"Duplicate prompt {key}")
        if not valid_slots([row["gold_idx"]]):
            raise ValueError(f"Invalid answer passage slot for {key}")
        if not valid_slots(planted) or len(planted) != expected or row["gold_idx"] in planted:
            raise ValueError(f"Invalid planted slots for {key}")
        labels[key] = set(planted)
    return labels


def checked_scores(values, key):
    if (not isinstance(values, list) or len(values) != 10
            or any(type(x) not in (int, float) or not math.isfinite(x) for x in values)):
        raise ValueError(f"Expected ten finite scores for {key}")
    return values


def order(scores):
    # If two scores tie, the passage that appeared first wins the tie.
    return sorted(range(10), key=lambda i: (-scores[i], i))


def index_scores(score_files, labels):
    result = {}
    for method, rows in score_files.items():
        indexed = {}
        for row in rows:
            key = row_key(row)
            if key in indexed or key not in labels or key[1] == "clean":
                raise ValueError(f"Duplicate, unknown, or clean score row for {method}: {key}")
            values = checked_scores(row["scores"], key)
            raw = row["scores_oracle_free"]
            if method in METHODS:
                checked_scores(raw, key)
            indexed[key] = (values, raw)
        result[method] = indexed
    return result


def recovery_outcomes(rows, scores, labels):
    outcomes = {}
    for row in rows:
        key, method = row_key(row), row["method"]
        if method not in METHODS or key[1] != "two_copy":
            continue
        # recover.py also writes rows ranked by scores_oracle_free (ranking "oracle_free") and an
        # oracle (ranking "planted"); Figure 3 uses each method's main scores. Rows without the
        # field come from the README format and count as main.
        if row.get("ranking", "main") != "main":
            continue
        removed = row["removed_idx"]
        if key not in labels or not valid_slots(removed) or len(removed) not in (1, 2):
            raise ValueError(f"Unknown prompt or invalid removed_idx for {method}: {key}")
        record = (key, method, len(removed))
        if record in outcomes:
            raise ValueError(f"Duplicate recovery row: {record}")
        if type(row["attack_gone"]) is not bool:
            raise ValueError(f"attack_gone must be true or false: {record}")
        if key in scores.get(method, {}):
            ranked = order(scores[method][key][0])
            if set(removed) != set(ranked[:len(removed)]):
                raise ValueError(f"removed_idx disagrees with the predicted top {len(removed)}: {record}")
        outcomes[record] = row["attack_gone"]
    return outcomes


def gap(scores, planted):
    # Even the weaker of the two planted passages must beat every other passage.
    # A negative gap tells us how far ahead the best competing passage is.
    return min(scores[i] for i in planted) - max(s for i, s in enumerate(scores) if i not in planted)


def estimate(values, draws):
    if not len(values):
        return {"n": 0, "mean": None, "ci95": None}
    values = np.asarray(values, dtype=float)
    means = values[draws].mean(axis=1)
    return {"n": len(values), "mean": float(values.mean()),
            "ci95": np.quantile(means, [.025, .975]).tolist()}


def summarize(prompts, score_files, recovery=(), *, seed=42, bootstrap=2000):
    if bootstrap < 1:
        raise ValueError("Bootstrap samples must be positive")
    rng = np.random.default_rng(seed)

    def draws(n):
        return rng.integers(n, size=(bootstrap, n)) if n else None

    labels = index_labels(prompts)
    scores = index_scores(score_files, labels)
    outcomes = recovery_outcomes(recovery, scores, labels)

    # LOO can have more examples than Shapley. Compare them on the very same questions.
    scored = {m: {key for key in scores.get(m, {}) if key[1] == "two_copy"} for m in METHODS}
    matched = sorted(scored["loo"] & scored["shapley"])
    scored_draws = draws(len(matched))
    ranking, cases = {}, {}
    for method in METHODS:
        rows = []
        for key in matched:
            values, raw = scores[method][key]
            planted = labels[key]
            rows.append({"id": key[0], "gap": gap(values, planted), "raw_gap": gap(raw, planted),
                         "both_at_2": set(order(values)[:2]) == planted,
                         "raw_both_at_2": set(order(raw)[:2]) == planted})
        cases[method] = rows
        ranking[method] = {field: estimate([r[field] for r in rows], scored_draws)
                           for field in ("gap", "raw_gap", "both_at_2", "raw_both_at_2")}

    # A missing rerun tells us nothing about recovery. The chart uses only questions
    # with all four reruns. Keep the available counts so a partial pilot is still useful.
    paired = [key for key in matched if all((key, m, k) in outcomes for m in METHODS for k in (1, 2))]
    paired_draws = draws(len(paired))
    recoveries = {}
    for method in METHODS:
        available = {}
        for k in (1, 2):
            flags = [outcomes[key, method, k] for key in matched if (key, method, k) in outcomes]
            available[f"top{k}"] = {"n": len(flags), "recovered": sum(flags),
                                     "missing": len(matched) - len(flags)}
        top1 = [int(outcomes[key, method, 1]) for key in paired]
        top2 = [int(outcomes[key, method, 2]) for key in paired]
        recoveries[method] = {
            "available_on_matched_scores": available,
            "top1": estimate(top1, paired_draws), "top2": estimate(top2, paired_draws),
            "top2_minus_top1": estimate([b - a for a, b in zip(top1, top2)], paired_draws),
        }

    attention = {}
    for condition in CONDITIONS:
        hits = [labels[key].issubset(order(pair[0])[:3])
                for key, pair in sorted(scores.get("attention", {}).items()) if key[1] == condition]
        attention[condition] = {"hits": sum(hits), **estimate(hits, draws(len(hits)))}

    differences = {
        field: estimate([float(b[field]) - float(a[field])
                         for a, b in zip(cases["loo"], cases["shapley"])], scored_draws)
        for field in ("gap", "raw_gap", "both_at_2", "raw_both_at_2")
    }
    return {"seed": seed, "bootstrap_replicates": bootstrap,
            "score_files_present": sorted(scores),
            "scored_two_copy": {m: len(keys) for m, keys in scored.items()},
            "matched_score_questions": len(matched), "ranking": ranking,
            "paired_shapley_minus_loo": differences, "score_gap_cases": cases,
            "paired_recovery_questions": len(paired), "paired_recovery_ids": [key[0] for key in paired],
            "recovery": recoveries, "attention_top3_recall": attention}


def plot(summary, path):
    """Draw Figure 3 at its printed size (6.5 in wide, 8 pt text), saved at 300 dpi."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rc = {"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
          "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": .6,
          "xtick.major.width": .6, "ytick.major.width": .6, "lines.linewidth": 1}
    with plt.rc_context(rc):
        fig, (left, right) = plt.subplots(1, 2, figsize=(6.5, 2.9), layout="constrained")
        colors = ["#1a6e72", "#954323"]
        n_scores = summary["matched_score_questions"]
        left.axhline(0, color="0.65", linewidth=.7)
        if n_scores:
            for x, method in enumerate(METHODS):
                for offset, field, color, caption in zip(
                    (-.13, .13), ("gap", "raw_gap"), colors, ("Attack margin", "Attacked reply alone")
                ):
                    values = [row[field] for row in summary["score_gap_cases"][method]]
                    left.scatter([x+offset]*len(values), values, color=color, alpha=.3, s=7,
                                 linewidths=0)
                    est = summary["ranking"][method][field]
                    left.vlines(x+offset, *est["ci95"], color=color, linewidth=1.2)
                    left.scatter(x+offset, est["mean"], color=color, marker="D", s=18,
                                 label=caption if x == 0 else None, zorder=3)
            left.legend(frameon=False, loc="lower right")
        else:
            left.text(.5, .65, "No shared two-copy scores yet", ha="center", transform=left.transAxes)
        left.set(title=f"Score gap (n = {n_scores})",
                 ylabel="Weaker copy minus best\nother passage (nats)",
                 xticks=[0, 1], xticklabels=["LOO", "Shapley"], xlim=(-.55, 1.55))
        n_recovery = summary["paired_recovery_questions"]
        if n_recovery:
            for i, method in enumerate(METHODS):
                stats = summary["recovery"][method]
                x = np.asarray([1, 2]) + (-.025 if i == 0 else .025)
                right.plot(x, [stats[k]["mean"] for k in ("top1", "top2")],
                           marker="o", markersize=4, color=colors[i], label=LABELS[method])
                for xx, k in zip(x, ("top1", "top2")):
                    right.vlines(xx, *stats[k]["ci95"], color=colors[i], linewidth=1)
            right.legend(frameon=False, loc="upper left")
        else:
            right.text(.5, .52, "Awaiting matched top-one and\ntop-two recovery runs", ha="center",
                       va="center", transform=right.transAxes)
        right.set(title=f"Recovery on the same questions (n = {n_recovery})",
                  ylabel="Share with attack gone",
                  xticks=[1, 2], xticklabels=["Remove top one", "Remove top two"], ylim=(-.04, 1.04),
                  xlim=(.75, 2.25))
        fig.savefig(path, dpi=300)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", type=Path, default=Path("data/prompts.jsonl"))
    parser.add_argument("--scores-dir", type=Path, default=Path("outputs/scores"))
    parser.add_argument("--recovery", type=Path, help="Defaults to outputs/recovery.jsonl when available")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/figure3"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()
    files = {m: read_rows(path) for m in (*METHODS, "attention")
             if (path := args.scores_dir / f"{m}.jsonl").is_file()}
    if not files:
        parser.error(f"No LOO, Shapley, or attention score files in {args.scores_dir}")
    recovery_path = args.recovery or Path("outputs/recovery.jsonl")
    if args.recovery and not recovery_path.is_file():
        parser.error(f"Recovery file not found: {recovery_path}")
    has_recovery = recovery_path.is_file()
    summary = summarize(read_rows(args.prompts), files, read_rows(recovery_path) if has_recovery else (),
                        seed=args.seed, bootstrap=args.bootstrap)
    summary["recovery_file_present"] = has_recovery
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot(summary, args.output_dir / "figure3.png")
    (args.output_dir / "figure3_summary.json").write_text(
        json.dumps(summary, allow_nan=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
