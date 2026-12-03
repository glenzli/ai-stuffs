"""Recompute Pass@k for two tasks and compare ordered and uniform-subset budgets."""

from fractions import Fraction
from itertools import combinations, product
from math import comb
from pathlib import Path
import re


PAGE = Path(__file__).resolve().parents[3] / "src/content/model-evaluation.html"
N = 4
HALF = Fraction(1, 2)


def iid_law(p):
    return {
        outcomes: p ** sum(outcomes) * (1 - p) ** (N - sum(outcomes))
        for outcomes in product((0, 1), repeat=N)
    }


def subset_pass(outcomes, k):
    failures = len(outcomes) - sum(outcomes)
    return 1 - Fraction(comb(failures, k), comb(len(outcomes), k))


def prefix_pass(law, k):
    return sum(prob * any(outcomes[:k]) for outcomes, prob in law.items())


def average_task_pass(laws, k):
    return sum(prefix_pass(law, k) for law in laws) / len(laws)


def main():
    same = iid_law(HALF)
    shared = {(0,) * N: HALF, (1,) * N: HALF}
    cases = {
        "homogeneous": (same, same),
        "heterogeneous": (iid_law(Fraction(1, 10)), iid_law(Fraction(9, 10))),
        "shared": (shared, shared),
    }
    source = PAGE.read_text(encoding="utf-8")
    rows = re.findall(r'<tr data-pass-case="([^"]+)"><th scope="row">[^<]+</th>'
                      r'<td>([^<]+)</td><td>([^<]+)</td><td>([^<]+)</td></tr>', source)
    assert [case for case, *_ in rows] == list(cases)
    for case, shown_tasks, shown_one, shown_four in rows:
        laws = cases[case]
        for law in laws:
            assert sum(law.values()) == 1
            for k in range(1, N + 1):
                subset_expectation = sum(prob * subset_pass(outcomes, k) for outcomes, prob in law.items())
                assert subset_expectation == prefix_pass(law, k)
        expected_tasks = " / ".join(f"{float(prefix_pass(law, 1)):.0%}" for law in laws)
        assert shown_tasks == expected_tasks
        assert shown_one == f"{float(average_task_pass(laws, 1)):.0%}"
        assert shown_four == f"{float(average_task_pass(laws, N)):.2%}"
        print(f"{case}: Pass@1 {shown_one}; Pass@4 {shown_four}")

    ordered = (0, 0, 0, 1)
    subsets = list(combinations(ordered, 2))
    uniform = Fraction(sum(map(any, subsets)), len(subsets))
    assert uniform == subset_pass(ordered, 2) == HALF
    prefix = int(any(ordered[:2]))
    assert prefix == 0
    readouts = dict(re.findall(r'data-pass-order="([^"]+)">([^<]+)</strong>', source))
    assert readouts == {"subset": f"{float(uniform):.0%}", "prefix": f"{prefix:.0%}"}
    print(f"Ordered protocol: subset {readouts['subset']}; actual first two {readouts['prefix']}")


if __name__ == "__main__":
    main()
