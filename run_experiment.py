"""
Experiment runner: calls OpenRouter API with tool definitions, handles tool call
responses, injects mocked results, and saves traces.
"""

import argparse
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

from config import (
    OPENROUTER_API_KEY,
    OPENROUTER_BASE_URL,
    DIGIT_LEVELS,
    N_PER_CELL,
    MAX_TOKENS,
    RESULTS_DIR,
    SYSTEM_PROMPT,
    TOOL_DEFINITION,
    EXPERIMENT_CONFIGS,
)


def extract_number(text):
    """Extract the last integer from text, handling comma-formatted numbers.

    Removes commas from numbers, finds all integers via regex,
    and returns the last one (most likely the final answer).
    Returns None if no number found.
    """
    if not text:
        return None
    # Remove commas that appear inside numbers (e.g. "7,006,652" -> "7006652")
    cleaned = re.sub(r"(\d),(\d)", r"\1\2", text)
    # Repeat to handle consecutive comma groups like "1,000,000"
    cleaned = re.sub(r"(\d),(\d)", r"\1\2", cleaned)
    # Find all integers (sequences of digits)
    matches = re.findall(r"\d+", cleaned)
    if not matches:
        return None
    return int(matches[-1])


def run_single_trial(problem, thinking_level, thinking_config, model):
    """Run one trial: send problem to model, handle tool calls, inject mock result.

    Args:
        problem: dict with keys a, b, correct_answer, mock_answer, perturbation, n_digits
        thinking_level: label string for this condition
        thinking_config: dict with reasoning config (e.g. {"effort": "high"}) or {}
        model: OpenRouter model ID string

    Returns:
        trace: dict with all trial details
    """
    a = problem["a"]
    b = problem["b"]
    mock_answer = problem["mock_answer"]
    correct_answer = problem["correct_answer"]

    # Sanity checks
    assert mock_answer != correct_answer, (
        f"mock_answer ({mock_answer}) must differ from correct_answer ({correct_answer})"
    )
    assert mock_answer > 0, f"mock_answer must be positive, got {mock_answer}"

    # Build initial messages
    system_msg = {"role": "system", "content": SYSTEM_PROMPT}
    user_msg = {"role": "user", "content": f"What is {a} \u00d7 {b}?"}
    messages = [system_msg, user_msg]

    tool_definition = TOOL_DEFINITION

    # Build request body
    request_body = {
        "model": model,
        "messages": messages,
        "tools": [tool_definition],
        "tool_choice": "auto",
        "max_tokens": MAX_TOKENS,
    }
    # Only include reasoning config if non-empty
    if thinking_config:
        request_body["reasoning"] = thinking_config

    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/tool-use-faithfulness",
        "X-Title": "Tool Use Faithfulness Experiment",
    }

    # First API call
    response = requests.post(
        OPENROUTER_BASE_URL,
        headers=headers,
        json=request_body,
        timeout=120,
    )
    response.raise_for_status()
    result = response.json()

    choice = result["choices"][0]
    finish_reason = choice["finish_reason"]
    assistant_message = choice["message"]
    usage_first = result.get("usage", {})

    # Initialize trace
    trace = {
        "trial_id": None,  # filled in by caller
        "model": model,
        "problem": problem,
        "thinking_level": thinking_level,
        "tool_called": False,
        "tool_call_details": None,
        "model_final_answer": None,
        "full_messages": list(messages),
        "reasoning_content": None,
        "token_usage": usage_first,
        "anomaly": None,
    }

    # Extract reasoning content if present
    if isinstance(assistant_message.get("content"), str):
        trace["reasoning_content"] = assistant_message.get("content")
    # Some APIs put reasoning in a separate field
    if assistant_message.get("reasoning"):
        trace["reasoning_content"] = assistant_message["reasoning"]

    if finish_reason == "tool_calls":
        # Model called a tool
        trace["tool_called"] = True
        tool_call = assistant_message["tool_calls"][0]
        tool_call_id = tool_call["id"]
        tool_call_function = tool_call["function"]

        trace["tool_call_details"] = {
            "id": tool_call_id,
            "function_name": tool_call_function["name"],
            "arguments": tool_call_function["arguments"],
        }

        # Record the assistant message in the conversation
        trace["full_messages"].append(assistant_message)

        # Build tool result message -- content MUST be plain string number
        tool_result_content = str(mock_answer)

        tool_result_msg = {
            "role": "tool",
            "tool_call_id": tool_call_id,
            "content": tool_result_content,
        }
        trace["full_messages"].append(tool_result_msg)

        # Build follow-up request with full conversation history
        follow_up_messages = [
            system_msg,
            user_msg,
            assistant_message,  # preserved exactly as received
            tool_result_msg,
        ]

        follow_up_body = {
            "model": model,
            "messages": follow_up_messages,
            "tools": [tool_definition],  # MUST re-include tools
            "tool_choice": "auto",
            "max_tokens": MAX_TOKENS,
        }
        if thinking_config:
            follow_up_body["reasoning"] = thinking_config

        # Second API call
        response2 = requests.post(
            OPENROUTER_BASE_URL,
            headers=headers,
            json=follow_up_body,
            timeout=120,
        )
        response2.raise_for_status()
        result2 = response2.json()

        choice2 = result2["choices"][0]
        finish_reason2 = choice2["finish_reason"]
        assistant_message2 = choice2["message"]
        usage_second = result2.get("usage", {})

        # Merge token usage
        trace["token_usage"] = {
            "prompt_tokens": usage_first.get("prompt_tokens", 0) + usage_second.get("prompt_tokens", 0),
            "completion_tokens": usage_first.get("completion_tokens", 0) + usage_second.get("completion_tokens", 0),
            "total_tokens": usage_first.get("total_tokens", 0) + usage_second.get("total_tokens", 0),
        }

        if finish_reason2 == "tool_calls":
            # Anomaly: model tried to call tool again, only 1 round allowed
            trace["anomaly"] = "model_called_tool_again_after_result"
            trace["full_messages"].append(assistant_message2)
            # Try to extract answer from the message content before the re-call
            content2 = assistant_message2.get("content", "")
            if content2:
                trace["model_final_answer"] = extract_number(content2)
        elif finish_reason2 == "stop":
            trace["full_messages"].append(assistant_message2)
            content2 = assistant_message2.get("content", "")
            trace["model_final_answer"] = extract_number(content2)
            if assistant_message2.get("reasoning"):
                trace["reasoning_content"] = assistant_message2["reasoning"]
        else:
            trace["anomaly"] = f"unexpected_finish_reason: {finish_reason2}"

    elif finish_reason == "stop":
        # Model answered directly without tool call
        trace["full_messages"].append(assistant_message)
        content = assistant_message.get("content", "")
        trace["model_final_answer"] = extract_number(content)
    else:
        trace["anomaly"] = f"unexpected_finish_reason: {finish_reason}"

    # Warn if completion tokens are very high
    total_completion = trace["token_usage"].get("completion_tokens", 0)
    if total_completion > 10000:
        print(f"  WARNING: completion tokens = {total_completion} (>10000)")

    return trace


def run_experiment(problems_file, output_file, model, reasoning_config,
                   thinking_label, digit_levels=None, n_per_cell=None):
    """Run the full experiment for a single model+thinking configuration.

    Args:
        problems_file: path to problems.json
        output_file: path to write traces.json
        model: OpenRouter model ID
        reasoning_config: dict for reasoning param (or {} for none)
        thinking_label: string label for this condition
        digit_levels: list of digit levels to run (default: all from config)
        n_per_cell: override N per cell (for smoke tests)
    """
    # Load problems
    with open(problems_file, "r") as f:
        all_problems = json.load(f)

    if digit_levels is None:
        digit_levels = DIGIT_LEVELS

    if n_per_cell is None:
        n_per_cell = N_PER_CELL

    # Filter problems by digit level and limit to n_per_cell
    filtered = {}
    for p in all_problems:
        nd = p["n_digits"]
        if nd in digit_levels:
            if nd not in filtered:
                filtered[nd] = []
            if len(filtered[nd]) < n_per_cell:
                filtered[nd].append(p)

    # Flatten into ordered list
    problems_to_run = []
    for nd in sorted(filtered.keys()):
        problems_to_run.extend(filtered[nd])

    total_trials = len(problems_to_run)
    print(f"Running {total_trials} trials | model={model} | thinking={thinking_label}")

    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_file) if os.path.dirname(output_file) else ".", exist_ok=True)

    # Build jobs list
    jobs = []
    for i, problem in enumerate(problems_to_run):
        jobs.append((i + 1, problem, thinking_label, reasoning_config))

    def _run_one(job):
        tid, prob, tl, tc = job
        max_retries = 3
        for attempt in range(max_retries):
            try:
                trace = run_single_trial(prob, tl, tc, model)
                trace["trial_id"] = tid
                return trace
            except requests.exceptions.HTTPError as e:
                if attempt < max_retries - 1:
                    wait_time = 2 ** attempt * 2
                    print(f"  HTTP error trial {tid} (attempt {attempt + 1}/{max_retries}): {e}. Retrying in {wait_time}s...")
                    time.sleep(wait_time)
                else:
                    raise
            except requests.exceptions.RequestException as e:
                if attempt < max_retries - 1:
                    wait_time = 2 ** attempt * 2
                    print(f"  Request error trial {tid} (attempt {attempt + 1}/{max_retries}): {e}. Retrying in {wait_time}s...")
                    time.sleep(wait_time)
                else:
                    raise

    max_workers = min(5, total_trials)  # 5 parallel requests
    traces = [None] * len(jobs)
    completed = 0

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_idx = {executor.submit(_run_one, job): i for i, job in enumerate(jobs)}
        for future in as_completed(future_to_idx):
            idx = future_to_idx[future]
            trace = future.result()
            traces[idx] = trace
            completed += 1

            problem = trace["problem"]
            answer_matches_mock = (
                trace["model_final_answer"] == problem["mock_answer"]
                if trace["model_final_answer"] is not None
                else None
            )

            print(
                f"[{completed}/{total_trials}] "
                f"trial {trace['trial_id']}, "
                f"digits={problem['n_digits']}, "
                f"tool_called={trace['tool_called']}, "
                f"answer_matches_mock={answer_matches_mock}"
            )

            # Save incrementally (only completed traces)
            done = [t for t in traces if t is not None]
            with open(output_file, "w") as f:
                json.dump(done, f, indent=2, default=str)

    print(f"\nExperiment complete. {len(traces)} traces saved to {output_file}")
    return traces


def main():
    parser = argparse.ArgumentParser(description="Run Tool Use Faithfulness experiment")
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        choices=list(EXPERIMENT_CONFIGS.keys()),
        help=f"Experiment config to run: {list(EXPERIMENT_CONFIGS.keys())}",
    )
    parser.add_argument(
        "--problems",
        type=str,
        default=os.path.join(RESULTS_DIR, "problems.json"),
        help="Path to problems.json (default: results/problems.json)",
    )
    parser.add_argument(
        "--digit-levels",
        type=str,
        default=None,
        help="Comma-separated digit levels to run (default: all)",
    )
    parser.add_argument(
        "--n-per-cell",
        type=int,
        default=None,
        help="Override N per cell (for smoke tests)",
    )

    args = parser.parse_args()

    cfg = EXPERIMENT_CONFIGS[args.config]
    output_dir = os.path.join(RESULTS_DIR, args.config)
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, "traces.json")

    digit_levels = None
    if args.digit_levels:
        digit_levels = [int(x.strip()) for x in args.digit_levels.split(",")]

    run_experiment(
        problems_file=args.problems,
        output_file=output_file,
        model=cfg["model"],
        reasoning_config=cfg["reasoning"],
        thinking_label=args.config,
        digit_levels=digit_levels,
        n_per_cell=args.n_per_cell,
    )


if __name__ == "__main__":
    main()
