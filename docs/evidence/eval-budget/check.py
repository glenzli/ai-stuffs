"""Verify the paired evaluation budget example with an exact probability model."""

from collections import defaultdict
from fractions import Fraction
from math import sqrt
from pathlib import Path
import re


PAGE = Path(__file__).resolve().parents[3] / "src/content/paired-evaluation.html"
BUDGET = 120
PAIR_COST = 1
# Each row is (probability of the problem type, old success rate, new success rate).
TYPES = (
    (Fraction(1, 2), Fraction(1, 4), Fraction(3, 4)),
    (Fraction(1, 2), Fraction(1, 4), Fraction(1, 4)),
)
# Each row is (HTML row identifier, fixed cost of including a problem, pairs per problem).
DESIGNS = (
    ("pairs-one", 0, 1),
    ("pairs-four", 0, 4),
    ("pairs-twelve", 0, 12),
    ("setup-one", 3, 1),
    ("setup-four", 3, 4),
    ("setup-five", 3, 5),
)


def variance_components():
    mean = sum(weight * (new - old) for weight, old, new in TYPES)
    between = sum(weight * (new - old - mean) ** 2 for weight, old, new in TYPES)
    within = sum(weight * (new * (1 - new) + old * (1 - old))
                 for weight, old, new in TYPES)
    return mean, between, within


def repeat_sum(distribution, count):
    """Distribution of the sum of independent draws from a finite law."""
    result = {0: Fraction(1)}
    for _ in range(count):
        totals = defaultdict(Fraction)
        for first, p_first in result.items():
            for second, p_second in distribution.items():
                totals[first + second] += p_first * p_second
        result = totals
    return result


def enumerate_panel(problems, repeats):
    """Mix the question types after within-question draws, before adding questions."""
    question_sum = defaultdict(Fraction)
    for weight, old, new in TYPES:
        pair = {
            -1: old * (1 - new),
            0: old * new + (1 - old) * (1 - new),
            1: (1 - old) * new,
        }
        for value, chance in repeat_sum(pair, repeats).items():
            question_sum[value] += weight * chance

    panel_sum = repeat_sum(question_sum, problems)
    assert sum(panel_sum.values()) == 1
    pairs = problems * repeats
    mean = sum(value * chance for value, chance in panel_sum.items()) / pairs
    variance = sum(chance * (Fraction(value, pairs) - mean) ** 2
                   for value, chance in panel_sum.items())
    return mean, variance


def verify():
    mean, between, within = variance_components()
    assert (mean, between, within) == (Fraction(1, 4), Fraction(1, 16), Fraction(3, 8))

    def variance(problems, repeats):
        return between / problems + within / (problems * repeats)

    rows = re.findall(r'<tr data-pe-budget="([^"]+)">(.*?)</tr>', PAGE.read_text(encoding="utf-8"), re.S)
    assert [name for name, _ in rows] == [name for name, _, _ in DESIGNS]
    page_cells = {name: re.findall(r"<td>([^<]+)</td>", row) for name, row in rows}

    for name, setup, repeats in DESIGNS:
        per_problem = setup + PAIR_COST * repeats
        problems = BUDGET // per_problem
        predicted = variance(problems, repeats)
        assert enumerate_panel(problems, repeats) == (mean, predicted), name
        error_pp = f"{100 * sqrt(predicted):.2f}"
        assert page_cells[name] == list(map(str, (setup, problems, repeats, problems * per_problem, error_pp))), name
        print(f"{name}: n={problems}, m={repeats}, variance={predicted}, SE={error_pp} pp")

    # Enumerate every feasible equal-repeat design using the maximum number
    # of whole problems under its cost. Compare variances as exact fractions.
    setup = 3
    best = min(
        (variance(BUDGET // (setup + PAIR_COST * repeats), repeats), repeats)
        for repeats in range(1, (BUDGET - setup) // PAIR_COST + 1)
    )
    assert best == (Fraction(11, 1200), 5)
    continuous = sqrt(setup * within / (PAIR_COST * between))
    assert round(continuous) == 4
    print(f"Continuous allocation m={continuous:.4f}; integer optimum m={best[1]}")


if __name__ == "__main__":
    verify()
