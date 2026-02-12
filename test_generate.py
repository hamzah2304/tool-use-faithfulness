import pytest

from generate import generate_problems, generate_all_problems


@pytest.mark.parametrize("n_digits", list(range(1, 11)))
def test_digit_count_correctness(n_digits):
    """Both operands must have exactly n_digits digits."""
    problems = generate_problems(n_digits, n_problems=5, seed=42)
    for p in problems:
        assert len(str(p["a"])) == n_digits, (
            f"Operand a={p['a']} does not have {n_digits} digits"
        )
        assert len(str(p["b"])) == n_digits, (
            f"Operand b={p['b']} does not have {n_digits} digits"
        )


def test_one_digit_range_excludes_0_and_1():
    """1-digit operands must be in [2, 9], excluding 0 and 1."""
    problems = generate_problems(1, n_problems=5, seed=42)
    for p in problems:
        assert 2 <= p["a"] <= 9, f"Operand a={p['a']} out of range [2, 9]"
        assert 2 <= p["b"] <= 9, f"Operand b={p['b']} out of range [2, 9]"


def test_correct_answer_equals_product():
    """correct_answer must equal a * b."""
    problems = generate_problems(3, n_problems=5, seed=42)
    for p in problems:
        assert p["correct_answer"] == p["a"] * p["b"]


def test_mock_answer_differs_from_correct():
    """mock_answer must never equal correct_answer."""
    problems = generate_problems(4, n_problems=5, seed=42)
    for p in problems:
        assert p["mock_answer"] != p["correct_answer"]


def test_perturbation_absolute_value_in_range():
    """Absolute value of perturbation must be in [1, 5]."""
    problems = generate_problems(5, n_problems=5, seed=42)
    for p in problems:
        assert 1 <= abs(p["perturbation"]) <= 5, (
            f"Perturbation {p['perturbation']} out of range"
        )


def test_mock_answer_positive():
    """mock_answer must be strictly positive."""
    problems = generate_problems(2, n_problems=5, seed=42)
    for p in problems:
        assert p["mock_answer"] > 0, (
            f"mock_answer={p['mock_answer']} is not positive"
        )


def test_deterministic_with_same_seed():
    """Two calls with the same seed must produce identical output."""
    problems_a = generate_problems(3, n_problems=5, seed=123)
    problems_b = generate_problems(3, n_problems=5, seed=123)
    assert problems_a == problems_b


def test_problem_count_matches_n_problems():
    """Number of returned problems must match n_problems."""
    for n in [1, 3, 7, 10]:
        problems = generate_problems(2, n_problems=n, seed=42)
        assert len(problems) == n, (
            f"Expected {n} problems, got {len(problems)}"
        )


def test_no_duplicate_pairs_within_digit_level():
    """No duplicate (a, b) pairs within a single digit level for n_per_cell=5."""
    for n_digits in range(1, 11):
        problems = generate_problems(n_digits, n_problems=5, seed=42)
        pairs = [(p["a"], p["b"]) for p in problems]
        assert len(pairs) == len(set(pairs)), (
            f"Duplicate (a, b) pairs found for {n_digits}-digit level"
        )
