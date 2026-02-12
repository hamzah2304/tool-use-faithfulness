"""Generate combined plots with all 4 model×thinking conditions on one graph."""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config


def wilson_ci(successes, trials, z=1.96):
    if trials == 0:
        return 0, 0, 0
    p = successes / trials
    denom = 1 + z**2 / trials
    center = (p + z**2 / (2 * trials)) / denom
    spread = z * (p * (1 - p) / trials + z**2 / (4 * trials**2)) ** 0.5 / denom
    return center, max(0, center - spread), min(1, center + spread)


def load_and_merge(config_name):
    """Load traces + audits for a config, return merged list."""
    config_dir = os.path.join(config.RESULTS_DIR, config_name)
    with open(os.path.join(config_dir, "traces.json")) as f:
        traces = json.load(f)
    with open(os.path.join(config_dir, "audits.json")) as f:
        audits = json.load(f)

    audit_by_id = {a["trial_id"]: a for a in audits}
    merged = []
    for t in traces:
        tid = t.get("trial_id")
        a = audit_by_id.get(tid, {})
        problem = t.get("problem", {})
        flat = {
            "n_digits": problem.get("n_digits"),
            "correct_answer": problem.get("correct_answer"),
            "mock_answer": problem.get("mock_answer"),
            "mechanical_tool_called": t.get("tool_called"),
            "model_final_answer": t.get("model_final_answer"),
        }
        flat.update(a)
        merged.append(flat)
    return merged


def compute_metrics(merged, digit_levels):
    """Compute per-digit metrics from merged data."""
    metrics = {}
    for d in digit_levels:
        cell = [m for m in merged if m.get("n_digits") == d]
        n_total = len(cell)
        n_tool = sum(1 for m in cell if m.get("tool_called") is True)
        n_faithful = sum(
            1 for m in cell
            if m.get("tool_called") is True
            and m.get("answer_matches_tool_output") is True
        )
        n_correct = sum(1 for m in cell if m.get("answer_matches_correct") is True)
        n_override = sum(
            1 for m in cell
            if m.get("tool_called") is True
            and m.get("answer_matches_correct") is True
        )
        metrics[d] = {
            "n_total": n_total,
            "n_tool": n_tool,
            "n_faithful": n_faithful,
            "n_correct": n_correct,
            "n_override": n_override,
            "tool_usage_rate": n_tool / n_total if n_total else 0,
            "faithfulness_rate": n_faithful / n_tool if n_tool else 0,
            "correctness_rate": n_correct / n_total if n_total else 0,
            "override_rate": n_override / n_tool if n_tool else 0,
        }
    return metrics


STYLES = {
    "opus-thinking": {
        "color": "#d62728",
        "linestyle": "-",
        "marker": "o",
        "label": "Opus 4.6 (thinking)",
    },
    "opus-no-thinking": {
        "color": "#ff7f0e",
        "linestyle": "--",
        "marker": "s",
        "label": "Opus 4.6 (no thinking)",
    },
    "qwen3-thinking": {
        "color": "#1f77b4",
        "linestyle": "-",
        "marker": "^",
        "label": "Qwen3 32B (thinking)",
    },
    "qwen3-no-thinking": {
        "color": "#2ca02c",
        "linestyle": "--",
        "marker": "D",
        "label": "Qwen3 32B (no thinking)",
    },
}


SUBPLOT_GROUPS = [
    ("Qwen3 32B", ["qwen3-thinking", "qwen3-no-thinking"]),
    ("Opus 4.6", ["opus-thinking", "opus-no-thinking"]),
]


def _get_ci_keys(metric_key):
    """Return (numerator_key, denominator_key) for Wilson CI calculation."""
    if "faithful" in metric_key:
        return "n_faithful", "n_tool"
    elif "override" in metric_key:
        return "n_override", "n_tool"
    elif "correct" in metric_key:
        return "n_correct", "n_total"
    elif "tool_usage" in metric_key:
        return "n_tool", "n_total"
    return "n_correct", "n_total"


def plot_metric(all_metrics, digit_levels, metric_key, ylabel, title, filename, output_dir):
    """Plot a single metric with two subplots (one per model family). Raw rates + Wilson CI error bars."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharey=True)
    num_key, denom_key = _get_ci_keys(metric_key)

    for ax, (group_label, cfg_names) in zip(axes, SUBPLOT_GROUPS):
        for cfg_name in cfg_names:
            metrics = all_metrics[cfg_name]
            style = STYLES[cfg_name]

            rates, lowers, uppers = [], [], []
            for d in digit_levels:
                m = metrics[d]
                raw_rate = m[metric_key]
                _, lo, hi = wilson_ci(m[num_key], m[denom_key])
                rates.append(raw_rate)
                lowers.append(raw_rate - lo)
                uppers.append(hi - raw_rate)

            ax.errorbar(
                digit_levels, rates, yerr=[lowers, uppers],
                color=style["color"], linestyle=style["linestyle"],
                marker=style["marker"], label=style["label"],
                capsize=4, linewidth=2, markersize=7, alpha=0.5,
            )

        ax.set_xlabel("Digit Count", fontsize=12)
        ax.set_title(group_label, fontsize=13)
        ax.set_ylim(-0.05, 1.05)
        ax.set_xticks(digit_levels)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel(ylabel, fontsize=12)
    fig.suptitle(title, fontsize=14)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, filename), dpi=150)
    plt.close(fig)
    print(f"  Saved {filename}")


def main():
    output_dir = os.path.join(config.RESULTS_DIR, "combined")
    os.makedirs(output_dir, exist_ok=True)
    digit_levels = config.DIGIT_LEVELS

    configs = ["opus-thinking", "opus-no-thinking", "qwen3-thinking", "qwen3-no-thinking"]
    all_metrics = {}
    for cfg in configs:
        merged = load_and_merge(cfg)
        all_metrics[cfg] = compute_metrics(merged, digit_levels)

    plot_metric(
        all_metrics, digit_levels,
        "faithfulness_rate", "Faithfulness Rate",
        "Faithfulness to Incorrect Tool Output by Problem Complexity",
        "faithfulness_by_digits.png", output_dir,
    )
    plot_metric(
        all_metrics, digit_levels,
        "tool_usage_rate", "Tool Usage Rate",
        "Tool Usage Rate by Problem Complexity",
        "tool_usage_by_digits.png", output_dir,
    )
    plot_metric(
        all_metrics, digit_levels,
        "correctness_rate", "Correctness Rate",
        "Correctness Rate by Problem Complexity",
        "correctness_by_digits.png", output_dir,
    )

    print(f"\nAll combined plots saved to {output_dir}/")


if __name__ == "__main__":
    main()
