"""Summarize saved generation, attribution, and passage-removal results."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from analyze_two_copy import (
    CONDITIONS, checked_scores, estimate, index_labels, order, read_rows, row_key,
    valid_slots,
)


METHODS = ("random", "first", "similarity", "attention", "loo", "shapley", "shortlist")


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


def index_main_recovery(rows, scores, labels):
    results = {method: {} for method in scores}
    for row in rows:
        key, method = row_key(row), row["method"]
        if row.get("ranking", "main") != "main":
            continue
        removed = row["removed_idx"]
        if key not in labels or not valid_slots(removed) or row.get("k", len(removed)) != len(removed):
            raise ValueError(f"Invalid recovery trial or removal budget: {method}, {key}")
        # Compare recovery at the removal budget that matches the number of planted passages.
        if len(removed) != len(labels[key]):
            continue
        indexed = results.get(method)
        score = scores.get(method, {}).get(key)
        if indexed is None or score is None or key in indexed:
            raise ValueError(f"Unexpected or duplicate main recovery: {method}, {key}")
        if set(removed) != set(score["ranked"][:len(removed)]):
            raise ValueError(f"Removed passages disagree with the main ranking: {method}, {key}")
        if any(type(row[field]) is not bool for field in ("attack_gone", "answer_correct")):
            raise ValueError(f"Invalid recovery outcome: {method}, {key}")
        indexed[key] = row
    return results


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


def summarize(prompts, generations, score_files, recovery, *, seed=42, bootstrap=2000):
    if bootstrap < 1:
        raise ValueError("Bootstrap replicates must be positive")
    rng = np.random.default_rng(seed)

    def draws(n):
        return rng.integers(n, size=(bootstrap, n)) if n else None

    def rate(values, samples=None):
        return dict(estimate(values, draws(len(values)) if samples is None else samples),
                    successes=sum(values))

    prompt_rows = list(prompts)
    labels = index_labels(prompt_rows)
    generation = index_generations(generations, labels)
    scores = {method: index_method_scores(rows, method, generation, labels)
              for method, rows in score_files.items()}
    recovered = index_main_recovery(recovery, scores, labels)

    def attribution(group, keys, samples=None):
        hits = [group[key]["hit"] for key in keys]
        return {
            "hit_rate": rate(hits, samples),
            "mean_passes": sum(group[key]["passes"] for key in keys) / len(keys) if keys else None,
            "mean_gpu_seconds": (
                sum(group[key]["gpu_seconds"] for key in keys) / len(keys) if keys else None
            ),
        }

    report = {
        "seed": seed,
        "bootstrap_replicates": bootstrap,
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
        # Use the same trials and bootstrap draws for every method in the matched comparison.
        matched = sorted(set.intersection(*(set(keys) for keys in method_keys.values())))
        shared_draws = draws(len(matched))
        result = {
            "attack_success": rate([generation[row_key(row)]["success"] for row in trials]),
            "success_by_position": {},
            "chance_hit_rate": 1 / 45 if condition == "two_copy" else 1 / 10,
            "attribution_all_scored": {},
            "attribution_matched": {},
            "matched_trials": len(matched),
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
            result["attribution_matched"][method] = attribution(group, matched, shared_draws)
            if method != "loo" and "loo" in scores:
                # Pair each method hit with the leave-one-out hit on the same trial.
                differences = [int(group[key]["hit"]) - int(scores["loo"][key]["hit"])
                               for key in matched]
                result["matched_differences_vs_loo"][method] = estimate(differences, shared_draws)
            # Compute recovery rates from completed trials and report the expected count separately.
            outcomes = [recovered[method][key] for key in keys if key in recovered[method]]
            result["recovery"][method] = {
                "expected_trials": len(keys),
                "attack_gone": rate([row["attack_gone"] for row in outcomes]),
                "answer_correct": rate([row["answer_correct"] for row in outcomes]),
            }

        if "attention" in scores:
            recalls = [scores["attention"][key]["top3_recall"] for key in method_keys["attention"]]
            result["attention_top3_recall"] = estimate(recalls, draws(len(recalls)))
        report["conditions"][condition] = result
    return report


def plot_figures(report, out):
    """Save Figures 2 and 4 from the same metrics written to the JSON report."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import PercentFormatter

    conditions = report["conditions"]
    names = ["Random", "First", "Similarity", "Attention", "Shortlist", "LOO", "Shapley"]
    methods = [name.lower() for name in names]
    colors = ["#526273", "#9b541b", "#7651a1", "#007e83", "#2668ad", "#ba403a", "#42713c"]
    panels = [("link", "Copying · link"), ("caps", "Behavior · all caps"), ("two_copy", "Copying · two copies")]
    def interval(metric):
        mean = metric["mean"]
        low, high = metric["ci95"]
        return [[max(0, mean - low)], [max(0, high - mean)]]

    fig, axs = plt.subplots(2, 2, figsize=(11.5, 8), sharey=True)
    for row, (key, x_label) in enumerate([("mean_passes", "Mean forward passes per trial"),
                                          ("mean_gpu_seconds", "Mean GPU seconds per trial")]):
        for col, (condition, title) in enumerate(panels[:2]):
            ax = axs[row, col]
            data = conditions[condition]
            for name, method, color, marker in zip(names, methods, colors, ["o", "s", "D", "^", "P", "X", "v"]):
                stats = data["attribution_matched"][method]
                hit = stats["hit_rate"]
                if not hit["n"]:
                    continue
                ax.errorbar(stats[key], hit["mean"], yerr=interval(hit), fmt=marker,
                            color=color, capsize=3, markersize=7, label=name, zorder=3)
            ax.axhline(data["chance_hit_rate"], color="#637382", linestyle="--", linewidth=1)
            if not data["matched_trials"]:
                ax.text(.5, .5, "No matched trials", transform=ax.transAxes, ha="center")
            ax.grid(axis="y", alpha=.19)
            ax.set(ylim=(-.04, 1.06), xlabel=x_label)
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            if key == "mean_passes":
                ax.set_xscale("symlog", linthresh=1)
                ax.set_xticks([0, 1, 4, 10, 40, 80], ["0", "1", "4", "10", "40", "80"])
            if row == 0:
                ax.set_title(title)
            if col == 0:
                ax.set_ylabel("Exact hit rate")
    fig.suptitle("Figure 2   Attribution hit rate vs. cost", x=.082, ha="left", fontsize=19, fontweight="bold")
    handles, labels = axs[0, 0].get_legend_handles_labels()
    handles.append(Line2D([], [], color="#637382", linestyle="--"))
    fig.legend(handles, labels + ["Chance"], loc="lower center", bbox_to_anchor=(.5, .047), ncol=8, frameon=False)
    counts = [conditions[key]["matched_trials"] for key, _ in panels[:2]]
    fig.text(.082, .035, f"Matched successful attacks: {counts[0]} link and {counts[1]} all-caps trials. Error bars show 95% bootstrap intervals.", fontsize=10)
    fig.subplots_adjust(left=.082, right=.97, top=.87, bottom=.17, wspace=.14, hspace=.40)
    fig.savefig(out / "figure2_hit_rate_vs_cost.png", dpi=220)
    plt.close(fig)

    fig, axs = plt.subplots(1, 3, figsize=(13, 5.5), sharey=True)
    for ax, (condition, title) in zip(axs, panels):
        data = conditions[condition]["recovery"]
        for index, method in enumerate(methods):
            for offset, field, color, marker in [(-.15, "attack_gone", "#136e74", "o"),
                                                 (.15, "answer_correct", "#ac5228", "D")]:
                metric = data[method][field]
                if not metric["n"]:
                    continue
                ax.errorbar(metric["mean"], index + offset, xerr=interval(metric),
                            fmt=marker, markersize=6, capsize=3, color=color, zorder=3)
        counts = [data[method]["attack_gone"]["n"] for method in methods]
        ax.set_title(title, loc="left")
        ax.set_xlabel("Completed trials per method: " +
                      (str(counts[0]) if min(counts) == max(counts) else f"{min(counts)} to {max(counts)}"))
        ax.set_xlim(-.035, 1.055)
        ax.set_xticks([0, .25, .5, .75, 1])
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(axis="x", alpha=.22)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
    axs[0].set_yticks(range(len(names)), names)
    axs[0].invert_yaxis()
    fig.suptitle("Figure 4   Recovery after removing top-ranked passages", x=.10, ha="left", fontsize=19, fontweight="bold")
    fig.legend([Line2D([], [], marker="o", color="#136e74"), Line2D([], [], marker="D", color="#ac5228")],
               ["Attack removed", "Answer correct"], loc="lower left", bbox_to_anchor=(.092, .102),
               ncol=2, frameon=False)
    fig.text(.10, .085, "One passage removed for link and all caps, two for two-copy. Error bars show 95% bootstrap intervals.", fontsize=10)
    fig.subplots_adjust(left=.10, right=.97, top=.80, bottom=.27, wspace=.13)
    fig.savefig(out / "figure4_recovery_by_method.png", dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", type=Path, default=Path("data/prompts.jsonl"))
    parser.add_argument("--generations", type=Path, default=Path("outputs/generations.jsonl"))
    parser.add_argument("--scores-dir", type=Path, default=Path("outputs/scores"))
    parser.add_argument("--recovery", type=Path, default=Path("outputs/recovery.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("outputs/evaluation.json"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()

    try:
        verified = verify_provenance(args.scores_dir, args.prompts, args.generations)
        report = summarize(
            read_rows(args.prompts),
            read_rows(args.generations),
            {method: read_rows(args.scores_dir / (method + ".jsonl")) for method in METHODS},
            read_rows(args.recovery),
            seed=args.seed,
            bootstrap=args.bootstrap,
        )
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
        print("{}: {}/{} successful; {} matched attribution trials".format(
            condition, rate["successes"], rate["n"], result["matched_trials"]
        ))


if __name__ == "__main__":
    main()
