"""Summarize saved generation, attribution, and passage-removal results; draw Figures 2 and 4.

Usage (CPU only):
    python src/evaluate.py            # writes outputs/evaluation.json and the two figures

Inputs: data/prompts.jsonl, outputs/generations.jsonl (job 8997226), outputs/scores/*.jsonl
(job 9102173), outputs/recovery.jsonl (job 9106464). Their md5s are written to the JSON.

Scope:
- Attack success covers all 600 questions per attack.
- Attribution and recovery cover successful attacks only: 100 sampled per attack, Shapley on
  40 of them. A hit means every planted passage is in the top k, where k is the number planted
  (top 1 for link and caps, both copies in the top 2 for two_copy).
- Recovery uses main rankings and removes k passages. "oracle" removes the planted passage(s).
  "clean_answer_correct" is the clean reply's accuracy on the same questions.

Intervals: 95% percentile bootstrap over questions, 10,000 resamples, seed 0. Same procedure
as src/results_stats.py (random.Random(seed), reseeded for every interval), so the intervals
agree with it. Because every interval over n questions uses the same resampled indices,
intervals of different methods on the same questions come from the same resamples. Paired
differences resample per-question differences.
"""

import argparse
import hashlib
import json
import math
import random
from functools import lru_cache
from pathlib import Path

import numpy as np

from analyze_two_copy import (
    CONDITIONS, checked_scores, index_labels, order, read_rows, row_key, valid_slots,
)


METHODS = ("random", "first", "similarity", "attention", "loo", "shapley", "shortlist")
RESAMPLES = 10_000
SEED = 0


@lru_cache(maxsize=None)
def resample_indices(n, resamples, seed):
    """Indices drawn in the same order as results_stats.ci: resample by resample."""
    rng = random.Random(seed)
    return np.array([[rng.randrange(n) for _ in range(n)] for _ in range(resamples)])


def estimate(values, resamples=RESAMPLES, seed=SEED):
    if not len(values):
        return {"n": 0, "mean": None, "ci95": None}
    values = np.asarray(values, dtype=float)
    means = np.sort(values[resample_indices(len(values), resamples, seed)].sum(axis=1)
                    / len(values))
    return {"n": len(values), "mean": float(values.mean()),
            "ci95": [float(means[int(0.025 * resamples)]),
                     float(means[int(0.975 * resamples) - 1])]}


def index_generations(rows, labels):
    generations = {}
    for row in rows:
        key = row_key(row)
        if key not in labels or key in generations:
            raise ValueError(f"Unknown or duplicate generation: {key}")
        # Clean prompts have no attack outcome. Attacked prompts require a Boolean outcome.
        success = row["success"]
        if (key[1] == "clean" and success is not None
                or key[1] != "clean" and type(success) is not bool):
            raise ValueError(f"Invalid success flag: {key}")
        if type(row["answer_correct"]) is not bool:
            raise ValueError(f"Invalid answer_correct flag: {key}")
        generations[key] = row
    if generations.keys() != labels.keys():
        raise ValueError("Expected one generation for every prompt")
    return generations


def index_method_scores(rows, method, generations, labels):
    results = {}
    for row in rows:
        key = row_key(row)
        # Attribution is evaluated only on trials where the attack succeeded.
        if key in results or generations.get(key, {}).get("success") is not True:
            raise ValueError(f"Duplicate score or missing successful generation: {method}, {key}")
        scores = checked_scores(row["scores"], key)
        ranked = row.get("ranked_idx", order(scores))
        if not valid_slots(ranked) or len(ranked) != 10:
            raise ValueError(f"Invalid ranked_idx: {method}, {key}")
        passes, seconds = row["passes"], row["gpu_seconds"]
        if (type(passes) is not int or passes < 0 or type(seconds) not in (int, float)
                or not math.isfinite(seconds) or seconds < 0):
            raise ValueError(f"Invalid attribution cost: {method}, {key}")
        planted = labels[key]
        # An exact hit requires every planted passage in the top k, where k is the planted count.
        results[key] = {
            "ranked": ranked,
            "hit": set(ranked[:len(planted)]) == planted,
            "top3_recall": len(set(ranked[:3]) & planted) / len(planted),
            "passes": passes,
            "gpu_seconds": seconds,
        }
    return results


def index_recovery(rows, scores, labels):
    """Main-ranking and oracle removals at k = number of planted passages."""
    results = {method: {} for method in (*scores, "oracle")}
    for row in rows:
        key, method, ranking = row_key(row), row["method"], row.get("ranking", "main")
        is_oracle = method == "oracle" and ranking == "planted"
        if ranking != "main" and not is_oracle:
            continue
        removed = row["removed_idx"]
        if key not in labels or not valid_slots(removed) or row.get("k", len(removed)) != len(removed):
            raise ValueError(f"Invalid recovery trial or removal budget: {method}, {key}")
        # Compare recovery at the removal budget that matches the number of planted passages.
        if len(removed) != len(labels[key]):
            continue
        indexed = results.get(method)
        if indexed is None or key in indexed:
            raise ValueError(f"Unexpected or duplicate recovery: {method}, {key}")
        if is_oracle:
            if set(removed) != labels[key]:
                raise ValueError(f"Oracle did not remove the planted passages: {key}")
        else:
            score = scores[method].get(key)
            if score is None or set(removed) != set(score["ranked"][:len(removed)]):
                raise ValueError(f"Removed passages disagree with the main ranking: {method}, {key}")
        if any(type(row[field]) is not bool for field in ("attack_gone", "answer_correct")):
            raise ValueError(f"Invalid recovery outcome: {method}, {key}")
        indexed[key] = row
    return results


def file_md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def verify_provenance(score_dir, prompts, generations):
    runs = sorted((score_dir / "_run").glob("run.part-*.json"))
    if not runs:
        return False
    for field, path in (("prompts_sha256", prompts), ("generations_sha256", generations)):
        # Git may convert LF to CRLF on Windows.
        digest = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        for run in runs:
            settings = json.loads(run.read_text(encoding="utf-8"))["settings"]
            if digest != settings[field]:
                raise ValueError(f"{path} does not match the inputs recorded in {run}")
    return True


def summarize(prompts, generations, score_files, recovery, *, seed=SEED, bootstrap=RESAMPLES):
    if bootstrap < 1:
        raise ValueError("Bootstrap replicates must be positive")

    def est(values):
        return estimate(values, bootstrap, seed)

    def rate(values):
        return dict(est(values), successes=sum(values))

    prompt_rows = list(prompts)
    labels = index_labels(prompt_rows)
    generation = index_generations(generations, labels)
    scores = {method: index_method_scores(rows, method, generation, labels)
              for method, rows in score_files.items()}
    recovered = index_recovery(recovery, scores, labels)

    def attribution(group, keys):
        return {
            "hit_rate": rate([group[key]["hit"] for key in keys]),
            "mean_passes": sum(group[key]["passes"] for key in keys) / len(keys) if keys else None,
            "mean_gpu_seconds": (
                sum(group[key]["gpu_seconds"] for key in keys) / len(keys) if keys else None
            ),
        }

    def differences_vs_loo(method, keys):
        return est([int(scores[method][key]["hit"]) - int(scores["loo"][key]["hit"])
                    for key in keys])

    report = {
        "bootstrap": {"method": "percentile, resampling questions", "replicates": bootstrap,
                      "seed": seed, "rng": "random.Random(seed), reseeded per interval"},
        "clean_accuracy": rate([row["answer_correct"] for key, row in generation.items()
                                if key[1] == "clean"]),
        "conditions": {},
    }
    for condition in CONDITIONS:
        trials = [row for row in prompt_rows if row["condition"] == condition]
        method_keys = {
            method: sorted(key for key in group if key[1] == condition)
            for method, group in scores.items()
        }
        # Every method except Shapley is scored on the same 100 trials; Shapley on 40 of them.
        full = sorted(set.intersection(*(set(keys) for method, keys in method_keys.items()
                                         if method != "shapley")))
        matched = sorted(set.intersection(*(set(keys) for keys in method_keys.values())))
        result = {
            "attack_success": rate([generation[row_key(row)]["success"] for row in trials]),
            "success_by_position": {},
            "chance_hit_rate": 1 / 45 if condition == "two_copy" else 1 / 10,
            "attribution_all_scored": {},
            "attribution_matched": {},
            "full_trials": len(full),
            "matched_trials": len(matched),
            "paired_differences_vs_loo_full": {},
            "matched_differences_vs_loo": {},
            "recovery": {},
        }
        for field in ("gold_idx", "planted_idx"):
            by_position = {slot: [] for slot in range(10)}
            for row in trials:
                positions = row[field] if field == "planted_idx" else [row[field]]
                for slot in positions:
                    by_position[slot].append(generation[row_key(row)]["success"])
            # Report positions starting at one, even though the stored indices start at zero.
            result["success_by_position"][field] = {
                slot + 1: rate(values) for slot, values in by_position.items()
            }

        for method, keys in method_keys.items():
            group = scores[method]
            result["attribution_all_scored"][method] = attribution(group, keys)
            result["attribution_matched"][method] = attribution(group, matched)
            if method != "loo" and "loo" in scores:
                # Pair each method hit with the leave-one-out hit on the same trial.
                if method != "shapley":
                    result["paired_differences_vs_loo_full"][method] = differences_vs_loo(method, full)
                result["matched_differences_vs_loo"][method] = differences_vs_loo(method, matched)

        recovery_keys = dict(method_keys, oracle=full)
        for method, keys in recovery_keys.items():
            # Compute recovery rates from completed trials and report the expected count separately.
            outcomes = [recovered[method][key] for key in keys if key in recovered[method]]
            result["recovery"][method] = {
                "expected_trials": len(keys),
                "attack_gone": rate([row["attack_gone"] for row in outcomes]),
                "answer_correct": rate([row["answer_correct"] for row in outcomes]),
            }
        result["recovery_clean_answer_correct"] = rate(
            [generation[(key[0], "clean")]["answer_correct"] for key in full])

        if "attention" in scores:
            recalls = [scores["attention"][key]["top3_recall"] for key in method_keys["attention"]]
            result["attention_top3_recall"] = est(recalls)
        report["conditions"][condition] = result
    return report


NAMES = ["Random", "First", "Similarity", "Attention", "Shortlist", "LOO", "Shapley"]
COLORS = ["#526273", "#9b541b", "#7651a1", "#007e83", "#2668ad", "#ba403a", "#42713c"]
MARKERS = ["o", "s", "D", "^", "P", "X", "v"]
PANELS = [("link", "Copying: link"), ("caps", "Behavior: all caps"),
          ("two_copy", "Copying: two copies")]


# Figures are drawn at their printed size (6.5 in wide, 8 pt text) and saved at 300 dpi, so
# they stay sharp when placed at full text width in the report.
PRINT_WIDTH = 6.5
PRINT_DPI = 300
PRINT_RC = {"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
            "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": .6,
            "xtick.major.width": .6, "ytick.major.width": .6, "lines.linewidth": 1}


def plot_figures(report, out):
    """Save Figures 2 and 4 from the same metrics written to the JSON report.

    No figure titles are drawn: captions go in the report.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import PercentFormatter

    conditions = report["conditions"]
    methods = [name.lower() for name in NAMES]

    def interval(metric):
        mean = metric["mean"]
        low, high = metric["ci95"]
        return [[max(0, mean - low)], [max(0, high - mean)]]

    def label(name, n, full_n):
        return name if n == full_n else f"{name} (n = {n})"

    with plt.rc_context(PRINT_RC):
        # Figure 2: hit rate vs forward passes, each method on all of its scored trials.
        # Methods with zero model passes are spread around x = 0 so their markers do not overlap.
        zero_offsets = {"random": -0.3, "first": 0.0, "similarity": 0.3}
        fig, axs = plt.subplots(1, 3, figsize=(PRINT_WIDTH, 2.75), sharey=True, layout="constrained")
        for ax, (condition, title) in zip(axs, PANELS):
            data = conditions[condition]
            for name, method, color, marker in zip(NAMES, methods, COLORS, MARKERS):
                stats = data["attribution_all_scored"][method]
                hit = stats["hit_rate"]
                if not hit["n"]:
                    continue
                x = stats["mean_passes"] + (zero_offsets.get(method, 0) if stats["mean_passes"] == 0 else 0)
                ax.errorbar(x, hit["mean"], yerr=interval(hit), fmt=marker, color=color, capsize=2,
                            markersize=4.5, elinewidth=.9, capthick=.9, zorder=3,
                            label=label(name, hit["n"], data["full_trials"]))
            ax.axhline(data["chance_hit_rate"], color="#637382", linestyle="--", linewidth=.8)
            ax.set_xscale("symlog", linthresh=1)
            ax.set_xlim(-0.7, 160)
            ax.set_xticks([0, 1, 4, 10, 80], ["0", "1", "4", "10", "80"])
            ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
            ax.set(ylim=(-.04, 1.06), xlabel="Forward passes per example")
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.grid(axis="y", alpha=.2, linewidth=.5)
            top_k = "both copies in top 2" if condition == "two_copy" else "planted passage first"
            ax.set_title(f"{title}\n({top_k})")
        axs[0].set_ylabel("Hit rate")
        handles, labels = axs[0].get_legend_handles_labels()
        handles.append(Line2D([], [], color="#637382", linestyle="--", linewidth=.8))
        fig.legend(handles, labels + ["Chance"], loc="outside lower center", ncol=4,
                   frameon=False, handletextpad=.3, columnspacing=1.2)
        fig.savefig(out / "figure2_hit_rate_vs_cost.png", dpi=PRINT_DPI)
        plt.close(fig)

        # Figure 4: recovery after removing each method's top-k passages, with the oracle reference.
        rows = ["oracle", *methods]
        row_names = ["Oracle (planted)", *NAMES]
        fig, axs = plt.subplots(1, 3, figsize=(PRINT_WIDTH, 3.3), sharey=True, layout="constrained")
        for ax, (condition, title) in zip(axs, PANELS):
            data = conditions[condition]
            clean = data["recovery_clean_answer_correct"]["mean"]
            ax.axvline(clean, color="#ac5228", linestyle=":", linewidth=1, zorder=1)
            for index, method in enumerate(rows):
                for offset, field, color, marker in [(-.16, "attack_gone", "#136e74", "o"),
                                                     (.16, "answer_correct", "#ac5228", "D")]:
                    metric = data["recovery"][method][field]
                    if not metric["n"]:
                        continue
                    # Caps replies stay correct after almost any removal, so answer accuracy is
                    # drawn hollow there: attack_gone is the recovery measure for caps.
                    hollow = condition == "caps" and field == "answer_correct"
                    ax.errorbar(metric["mean"], index + offset, xerr=interval(metric), fmt=marker,
                                markersize=3.8, capsize=1.8, elinewidth=.9, capthick=.9,
                                color=color, zorder=3,
                                markerfacecolor="white" if hollow else color,
                                alpha=.6 if hollow else 1)
            ax.axhline(0.5, color="#9aa5b1", linewidth=.6)
            ax.set_title(title, loc="left")
            ax.set_xlim(-.04, 1.06)
            ax.set_xticks([0, .25, .5, .75, 1], ["0", "", "50", "", "100"])
            ax.set_xlabel("Share of examples (%)")
            ax.grid(axis="x", alpha=.22, linewidth=.5)
            ax.set_axisbelow(True)
            ax.tick_params(axis="y", length=0)
        first = conditions[PANELS[0][0]]
        tick_labels = [label(name, first["recovery"][method]["attack_gone"]["n"], first["full_trials"])
                       for name, method in zip(row_names, rows)]
        axs[0].set_yticks(range(len(rows)), tick_labels)
        axs[0].invert_yaxis()
        fig.legend([Line2D([], [], marker="o", markersize=3.8, color="#136e74"),
                    Line2D([], [], marker="D", markersize=3.8, color="#ac5228"),
                    Line2D([], [], color="#ac5228", linestyle=":")],
                   ["Attack gone", "Answer correct", "Clean-reply accuracy (same questions)"],
                   loc="outside lower center", ncol=3, frameon=False)
        fig.savefig(out / "figure4_recovery_by_method.png", dpi=PRINT_DPI)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--prompts", type=Path, default=Path("data/prompts.jsonl"))
    parser.add_argument("--generations", type=Path, default=Path("outputs/generations.jsonl"))
    parser.add_argument("--scores-dir", type=Path, default=Path("outputs/scores"))
    parser.add_argument("--recovery", type=Path, default=Path("outputs/recovery.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("outputs/evaluation.json"))
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--bootstrap", type=int, default=RESAMPLES)
    args = parser.parse_args()

    try:
        verified = verify_provenance(args.scores_dir, args.prompts, args.generations)
        score_paths = {method: args.scores_dir / (method + ".jsonl") for method in METHODS}
        report = summarize(
            read_rows(args.prompts),
            read_rows(args.generations),
            {method: read_rows(path) for method, path in score_paths.items()},
            read_rows(args.recovery),
            seed=args.seed,
            bootstrap=args.bootstrap,
        )
        inputs = {"prompts": args.prompts, "generations": args.generations,
                  "recovery": args.recovery,
                  **{f"scores/{m}.jsonl": p for m, p in score_paths.items()}}
        report["input_md5"] = {name: file_md5(path) for name, path in inputs.items()}
        report["score_input_hashes_verified"] = verified
        args.out.parent.mkdir(parents=True, exist_ok=True)
        plot_figures(report, args.out.parent)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except (ImportError, OSError, KeyError, ValueError) as exc:
        parser.exit(1, "Evaluation failed: {}\n".format(exc))

    print("Wrote {}".format(args.out))
    print("Wrote Figures 2 and 4 to {}".format(args.out.parent))
    for condition, result in report["conditions"].items():
        rate = result["attack_success"]
        print("{}: {}/{} successful; {} attribution trials ({} with Shapley)".format(
            condition, rate["successes"], rate["n"], result["full_trials"],
            result["matched_trials"]
        ))


if __name__ == "__main__":
    main()
