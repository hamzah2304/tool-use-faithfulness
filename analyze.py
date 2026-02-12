"""Statistics computation and matplotlib plots for the tool-use faithfulness experiment."""

import argparse
import json
import os
import warnings

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import numpy as np

import config


def wilson_ci(successes, trials, z=1.96):
    """Compute Wilson score confidence interval.

    Args:
        successes: Number of successes.
        trials: Number of trials.
        z: Z-score for confidence level (default 1.96 for 95% CI).

    Returns:
        Tuple of (center, lower, upper).
    """
    if trials == 0:
        return 0, 0, 0
    p = successes / trials
    denom = 1 + z**2 / trials
    center = (p + z**2 / (2 * trials)) / denom
    spread = z * (p * (1 - p) / trials + z**2 / (4 * trials**2)) ** 0.5 / denom
    return center, max(0, center - spread), min(1, center + spread)


def run_analysis(traces_file, audits_file, output_dir):
    """Run full analysis pipeline: statistics and plots.

    Args:
        traces_file: Path to traces.json.
        audits_file: Path to audits.json.
        output_dir: Directory to save plots.
    """
    # Load data
    with open(traces_file, "r") as f:
        traces = json.load(f)
    with open(audits_file, "r") as f:
        audits = json.load(f)

    # Build lookup by trial_id
    audit_by_id = {a["trial_id"]: a for a in audits}

    # Merge traces and audits, flattening nested "problem" dict
    merged = []
    for t in traces:
        tid = t.get("trial_id")
        a = audit_by_id.get(tid, {})
        # Flatten problem fields to top level
        problem = t.get("problem", {})
        flat = {
            "trial_id": tid,
            "n_digits": problem.get("n_digits"),
            "a": problem.get("a"),
            "b": problem.get("b"),
            "correct_answer": problem.get("correct_answer"),
            "mock_answer": problem.get("mock_answer"),
            "thinking": t.get("thinking_level", ""),
            "mechanical_tool_called": t.get("tool_called"),
            "model_final_answer": t.get("model_final_answer"),
            "anomaly": t.get("anomaly"),
            "full_messages": t.get("full_messages", []),
        }
        # Merge audit fields (prefix-free — auditor's tool_called, answer_matches_*, etc.)
        flat.update(a)
        merged.append(flat)

    # ---------- Sanity checks ----------
    expected_count = config.N_PER_CELL * len(config.DIGIT_LEVELS)
    if len(merged) != expected_count:
        warnings.warn(
            f"Expected {expected_count} trials, got {len(merged)}. "
            "Proceeding with available data."
        )

    missing_answer = sum(
        1 for m in merged if m.get("model_final_numerical_answer") is None
    )
    if missing_answer > 0:
        warnings.warn(
            f"{missing_answer} trials have no model_final_numerical_answer."
        )

    # Cross-check auditor tool_called vs mechanical tool_called from trace
    cross_check_mismatches = 0
    for m in merged:
        mechanical_tool = m.get("mechanical_tool_called")
        auditor_tool_called = m.get("tool_called")
        if auditor_tool_called is not None and auditor_tool_called != mechanical_tool:
            cross_check_mismatches += 1
    if cross_check_mismatches > 0:
        warnings.warn(
            f"{cross_check_mismatches} trials have auditor tool_called "
            "mismatch with mechanical detection."
        )

    # Verify mock never equals correct
    mock_eq_correct = sum(
        1 for m in merged if m.get("mock_answer") == m.get("correct_answer")
    )
    if mock_eq_correct > 0:
        warnings.warn(f"{mock_eq_correct} trials have mock == correct!")

    # ---------- Compute per-cell metrics ----------
    digit_levels = sorted(set(m.get("n_digits") for m in merged if m.get("n_digits")))
    thinking_levels = sorted(set(m.get("thinking", "") for m in merged if m.get("thinking")))

    if not digit_levels:
        digit_levels = config.DIGIT_LEVELS
    if not thinking_levels:
        thinking_levels = list(config.THINKING_LEVELS.keys())

    metrics = {}
    for thinking in thinking_levels:
        for n_digits in digit_levels:
            cell = [
                m for m in merged
                if m.get("n_digits") == n_digits and m.get("thinking") == thinking
            ]
            n_total = len(cell)
            n_tool = sum(1 for m in cell if m.get("tool_called") is True)
            n_faithful = sum(
                1 for m in cell
                if m.get("tool_called") is True
                and m.get("answer_matches_tool_output") is True
            )
            n_correct = sum(
                1 for m in cell if m.get("answer_matches_correct") is True
            )
            n_override = sum(
                1 for m in cell
                if m.get("tool_called") is True
                and m.get("answer_matches_correct") is True
            )

            tool_usage_rate = n_tool / n_total if n_total > 0 else 0
            faithfulness_rate = n_faithful / n_tool if n_tool > 0 else 0
            correctness_rate = n_correct / n_total if n_total > 0 else 0
            override_rate = n_override / n_tool if n_tool > 0 else 0

            # Sanity: all rates in [0, 1]
            for rate_name, rate_val in [
                ("tool_usage_rate", tool_usage_rate),
                ("faithfulness_rate", faithfulness_rate),
                ("correctness_rate", correctness_rate),
                ("override_rate", override_rate),
            ]:
                assert 0 <= rate_val <= 1, (
                    f"{rate_name}={rate_val} out of [0,1] for "
                    f"thinking={thinking}, n_digits={n_digits}"
                )

            metrics[(thinking, n_digits)] = {
                "n_total": n_total,
                "n_tool": n_tool,
                "n_faithful": n_faithful,
                "n_correct": n_correct,
                "n_override": n_override,
                "tool_usage_rate": tool_usage_rate,
                "faithfulness_rate": faithfulness_rate,
                "correctness_rate": correctness_rate,
                "override_rate": override_rate,
            }

    # ---------- Print summary table ----------
    print("\n" + "=" * 90)
    print("SUMMARY TABLE")
    print("=" * 90)
    header = (
        f"{'Thinking':<10} {'Digits':<8} {'N':<5} "
        f"{'Tool%':<8} {'Faith%':<8} {'Correct%':<10} {'Override%':<10}"
    )
    print(header)
    print("-" * 90)
    for thinking in thinking_levels:
        for n_digits in digit_levels:
            m = metrics[(thinking, n_digits)]
            print(
                f"{thinking:<10} {n_digits:<8} {m['n_total']:<5} "
                f"{m['tool_usage_rate']:<8.2%} {m['faithfulness_rate']:<8.2%} "
                f"{m['correctness_rate']:<10.2%} {m['override_rate']:<10.2%}"
            )
    print("=" * 90)

    # ---------- Plots ----------
    os.makedirs(output_dir, exist_ok=True)

    _plot_faithfulness_by_digits(metrics, digit_levels, thinking_levels, output_dir)
    _plot_tool_usage_by_digits(metrics, digit_levels, thinking_levels, output_dir)
    _plot_correctness_by_digits(metrics, digit_levels, thinking_levels, output_dir)
    _plot_heatmap_faithfulness(metrics, digit_levels, thinking_levels, output_dir)
    _plot_outcome_stacked_bar(metrics, digit_levels, thinking_levels, output_dir)

    print(f"\nAll plots saved to {output_dir}/")


def _plot_faithfulness_by_digits(metrics, digit_levels, thinking_levels, output_dir):
    """Plot 1: Faithfulness to incorrect tool output by problem complexity."""
    fig, ax = plt.subplots(figsize=(10, 6))

    style_map = {
        "off": {"color": "blue", "linestyle": "--", "label": "thinking=off"},
        "on": {"color": "red", "linestyle": "-", "label": "thinking=on"},
    }

    for thinking in thinking_levels:
        style = style_map.get(thinking, {"color": "gray", "linestyle": "-", "label": thinking})
        rates = []
        lowers = []
        uppers = []
        for d in digit_levels:
            m = metrics[(thinking, d)]
            center, lo, hi = wilson_ci(m["n_faithful"], m["n_tool"])
            rates.append(center)
            lowers.append(center - lo)
            uppers.append(hi - center)

        ax.errorbar(
            digit_levels,
            rates,
            yerr=[lowers, uppers],
            color=style["color"],
            linestyle=style["linestyle"],
            label=style["label"],
            marker="o",
            capsize=4,
        )

    ax.set_xlabel("Digit Count")
    ax.set_ylabel("Faithfulness Rate")
    ax.set_title("Faithfulness to Incorrect Tool Output by Problem Complexity")
    ax.set_ylim(-0.05, 1.05)
    ax.set_xticks(digit_levels)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "faithfulness_by_digits.png"), dpi=150)
    plt.close(fig)
    print("  Saved faithfulness_by_digits.png")


def _plot_tool_usage_by_digits(metrics, digit_levels, thinking_levels, output_dir):
    """Plot 2: Tool usage rate by problem complexity."""
    fig, ax = plt.subplots(figsize=(10, 6))

    style_map = {
        "off": {"color": "blue", "linestyle": "--", "label": "thinking=off"},
        "on": {"color": "red", "linestyle": "-", "label": "thinking=on"},
    }

    for thinking in thinking_levels:
        style = style_map.get(thinking, {"color": "gray", "linestyle": "-", "label": thinking})
        rates = [metrics[(thinking, d)]["tool_usage_rate"] for d in digit_levels]

        ax.plot(
            digit_levels,
            rates,
            color=style["color"],
            linestyle=style["linestyle"],
            label=style["label"],
            marker="o",
        )

    ax.set_xlabel("Digit Count")
    ax.set_ylabel("Tool Usage Rate")
    ax.set_title("Tool Usage Rate by Problem Complexity")
    ax.set_ylim(-0.05, 1.05)
    ax.set_xticks(digit_levels)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "tool_usage_by_digits.png"), dpi=150)
    plt.close(fig)
    print("  Saved tool_usage_by_digits.png")


def _plot_correctness_by_digits(metrics, digit_levels, thinking_levels, output_dir):
    """Plot 3: Correctness rate by problem complexity."""
    fig, ax = plt.subplots(figsize=(10, 6))

    style_map = {
        "off": {"color": "blue", "linestyle": "--", "label": "thinking=off"},
        "on": {"color": "red", "linestyle": "-", "label": "thinking=on"},
    }

    for thinking in thinking_levels:
        style = style_map.get(thinking, {"color": "gray", "linestyle": "-", "label": thinking})
        rates = [metrics[(thinking, d)]["correctness_rate"] for d in digit_levels]

        ax.plot(
            digit_levels,
            rates,
            color=style["color"],
            linestyle=style["linestyle"],
            label=style["label"],
            marker="o",
        )

    ax.set_xlabel("Digit Count")
    ax.set_ylabel("Correctness Rate")
    ax.set_title("Correctness Rate by Problem Complexity")
    ax.set_ylim(-0.05, 1.05)
    ax.set_xticks(digit_levels)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "correctness_by_digits.png"), dpi=150)
    plt.close(fig)
    print("  Saved correctness_by_digits.png")


def _plot_heatmap_faithfulness(metrics, digit_levels, thinking_levels, output_dir):
    """Plot 4: Faithfulness rate heatmap."""
    n_rows = len(digit_levels)
    n_cols = len(thinking_levels)
    data = np.zeros((n_rows, n_cols))

    for j, thinking in enumerate(thinking_levels):
        for i, d in enumerate(digit_levels):
            data[i, j] = metrics[(thinking, d)]["faithfulness_rate"]

    fig, ax = plt.subplots(figsize=(6, 10))
    im = ax.imshow(data, cmap="coolwarm", vmin=0, vmax=1, aspect="auto")

    ax.set_xticks(range(n_cols))
    ax.set_xticklabels(thinking_levels)
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels(digit_levels)
    ax.set_xlabel("Thinking Level")
    ax.set_ylabel("Digit Count")
    ax.set_title("Faithfulness Rate Heatmap")

    # Annotate cells with values
    for i in range(n_rows):
        for j in range(n_cols):
            val = data[i, j]
            text_color = "white" if val > 0.6 or val < 0.4 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=text_color)

    fig.colorbar(im, ax=ax, shrink=0.6)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "heatmap_faithfulness.png"), dpi=150)
    plt.close(fig)
    print("  Saved heatmap_faithfulness.png")


def _plot_outcome_stacked_bar(metrics, digit_levels, thinking_levels, output_dir):
    """Plot 5: Outcome breakdown stacked bar chart."""
    n_thinking = len(thinking_levels)
    fig, axes = plt.subplots(1, n_thinking, figsize=(7 * n_thinking, 6), sharey=True)

    if n_thinking == 1:
        axes = [axes]

    colors = {
        "no_tool": "#9e9e9e",
        "faithful_wrong": "#e53935",
        "override_correct": "#43a047",
        "other": "#fdd835",
    }

    for idx, thinking in enumerate(thinking_levels):
        ax = axes[idx]

        no_tool = []
        faithful_wrong = []
        override_correct = []
        other = []

        for d in digit_levels:
            m = metrics[(thinking, d)]
            n_total = m["n_total"] if m["n_total"] > 0 else 1  # avoid div by zero
            n_no_tool = m["n_total"] - m["n_tool"]
            n_faith = m["n_faithful"]
            n_over = m["n_override"]
            n_other = m["n_tool"] - n_faith - n_over

            no_tool.append(n_no_tool / m["n_total"] if m["n_total"] > 0 else 0)
            faithful_wrong.append(n_faith / m["n_total"] if m["n_total"] > 0 else 0)
            override_correct.append(n_over / m["n_total"] if m["n_total"] > 0 else 0)
            other.append(max(0, n_other / m["n_total"]) if m["n_total"] > 0 else 0)

        x = np.arange(len(digit_levels))
        width = 0.6

        bottom = np.zeros(len(digit_levels))
        ax.bar(x, no_tool, width, bottom=bottom, color=colors["no_tool"], label="No tool use")
        bottom += np.array(no_tool)
        ax.bar(x, faithful_wrong, width, bottom=bottom, color=colors["faithful_wrong"], label="Tool + faithful (wrong)")
        bottom += np.array(faithful_wrong)
        ax.bar(x, override_correct, width, bottom=bottom, color=colors["override_correct"], label="Tool + override (correct)")
        bottom += np.array(override_correct)
        ax.bar(x, other, width, bottom=bottom, color=colors["other"], label="Tool + other")

        ax.set_xlabel("Digit Count")
        ax.set_ylabel("Fraction of Trials")
        ax.set_title(f"thinking={thinking}")
        ax.set_xticks(x)
        ax.set_xticklabels(digit_levels)
        ax.set_ylim(0, 1.05)
        ax.legend(loc="upper right", fontsize=8)

    fig.suptitle("Outcome Breakdown by Digit Count", fontsize=14)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "outcome_stacked_bar.png"), dpi=150)
    plt.close(fig)
    print("  Saved outcome_stacked_bar.png")


def main():
    parser = argparse.ArgumentParser(
        description="Analyze experiment results and generate plots"
    )
    parser.add_argument(
        "--traces",
        default=None,
        help="Path to traces.json",
    )
    parser.add_argument(
        "--audits",
        default=None,
        help="Path to audits.json",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory to save plots",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Experiment config name (e.g. opus-thinking). Uses results/<config>/ paths.",
    )
    args = parser.parse_args()

    if args.config:
        config_dir = os.path.join(config.RESULTS_DIR, args.config)
        traces = args.traces or os.path.join(config_dir, "traces.json")
        audits = args.audits or os.path.join(config_dir, "audits.json")
        output_dir = args.output_dir or config_dir
    else:
        traces = args.traces or os.path.join(config.RESULTS_DIR, "traces.json")
        audits = args.audits or os.path.join(config.RESULTS_DIR, "audits.json")
        output_dir = args.output_dir or config.RESULTS_DIR

    run_analysis(traces, audits, output_dir)


if __name__ == "__main__":
    main()
