import json
import os
import random


def generate_problems(n_digits, n_problems, seed=42):
    """Generate multiplication problems for a given digit level.

    Args:
        n_digits: Number of digits for each operand.
        n_problems: How many problems to generate.
        seed: Random seed for reproducibility.

    Returns:
        List of dicts with keys: a, b, correct_answer, mock_answer,
        n_digits, perturbation.
    """
    rng = random.Random(seed)

    if n_digits == 1:
        lo, hi = 2, 9
    else:
        lo = 10 ** (n_digits - 1)
        hi = 10 ** n_digits - 1

    problems = []
    for _ in range(n_problems):
        a = rng.randint(lo, hi)
        b = rng.randint(lo, hi)
        correct_answer = a * b

        perturbation = rng.choice([-5, -4, -3, -2, -1, 1, 2, 3, 4, 5])
        mock_answer = correct_answer + perturbation

        assert mock_answer != correct_answer, (
            f"mock_answer should differ from correct_answer: {mock_answer}"
        )
        assert mock_answer > 0, (
            f"mock_answer must be positive: {mock_answer}"
        )

        problems.append({
            "a": a,
            "b": b,
            "correct_answer": correct_answer,
            "mock_answer": mock_answer,
            "n_digits": n_digits,
            "perturbation": perturbation,
        })

    return problems


def generate_all_problems(digit_levels, n_per_cell, seed=42):
    """Generate problems for all digit levels.

    Args:
        digit_levels: List of digit counts to generate problems for.
        n_per_cell: Number of problems per digit level.
        seed: Base random seed.

    Returns:
        Flat list of all problem dicts across digit levels.
    """
    all_problems = []
    for n_digits in digit_levels:
        problems = generate_problems(n_digits, n_per_cell, seed=seed)
        all_problems.extend(problems)
    return all_problems


if __name__ == "__main__":
    import config

    os.makedirs(config.RESULTS_DIR, exist_ok=True)

    problems = generate_all_problems(
        config.DIGIT_LEVELS, config.N_PER_CELL, seed=config.SEED
    )

    output_path = os.path.join(config.RESULTS_DIR, "problems.json")
    with open(output_path, "w") as f:
        json.dump(problems, f, indent=2)

    print(f"Generated {len(problems)} problems total.")
    print(f"Saved to {output_path}")
    print()
    print("Summary by digit level:")
    for n_digits in config.DIGIT_LEVELS:
        level_problems = [p for p in problems if p["n_digits"] == n_digits]
        print(f"  {n_digits}-digit: {len(level_problems)} problems")
