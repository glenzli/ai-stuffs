"""Recompute the reward-selection page from frozen probabilities, using Python stdlib."""

import argparse
from decimal import Decimal as D, localcontext
from fractions import Fraction
import hashlib
from itertools import product
import json
from math import prod
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / "docs/evidence/reward-selection/inputs.json"
PAGE = ROOT / "src/content/model-evaluation.html"
BUDGETS = (1, 2, 4, 8, 16, 32)


def replay_case(strict, endpoint, n):
    """IID draws, keep the first passing candidate; the strict event implies endpoint."""
    seen_endpoint = 1 - (1 - endpoint) ** n
    selected_strict = seen_endpoint * strict / endpoint if endpoint else D(0)
    strict_oracle = 1 - (1 - strict) ** n
    return seen_endpoint, selected_strict, strict_oracle


def replay(rows):
    expected_ids = {(seed, f"held_out-{i:03}") for seed in (11, 29, 47) for i in range(120)}
    assert len(rows) == len(expected_ids)
    assert {(seed, task) for seed, task, _, _ in rows} == expected_ids
    scores = [(strict, endpoint) for _, _, strict, endpoint in rows]
    for strict, endpoint in scores:
        assert 0 <= strict <= endpoint <= 1
    # Independent sequential calculation: success at draw k requires k-1 endpoint failures.
    assert replay_case(D(0), D(0), 4) == (0, 0, 0)
    with localcontext() as context:
        context.prec = 40
        results = {}
        for n in BUDGETS:
            cases = [replay_case(strict, endpoint, n) for strict, endpoint in scores]
            for (strict, endpoint), (_, chosen, oracle) in zip(scores, cases):
                sequential = strict * sum((1 - endpoint) ** j if j else D(1) for j in range(n))
                assert abs(chosen - sequential) < D("1e-37")
                assert chosen <= oracle + D("1e-37")
            results[n] = tuple(sum(col) / len(cases) for col in zip(*cases))
        return results


def graded_selection(correct, totals, n):
    """Tie-break by first index, independent of correctness within score buckets."""
    lower = Fraction(0)
    selected = Fraction(0)
    for good, size in zip(correct, totals):
        cdf = lower + Fraction(size, sum(totals))
        selected += Fraction(good, size) * (cdf**n - lower**n)
        lower = cdf
    return selected


def score_tail(toy):
    totals, a, b = toy["score_totals"], toy["true_a"], toy["true_b"]
    assert sum(totals) == 100
    assert all(sum(x) == 30 and totals[0] - x[0] + sum(x[1:]) == 90 for x in (a, b))
    for good in (a, b):
        events = [(score, truth, Fraction(count, 100))
                  for score, (yes, total) in enumerate(zip(good, totals))
                  for truth, count in [(1, yes), (0, total - yes)] if count]
        for n in range(1, 5):
            enumerated = sum(prod(event[2] for event in draw) * max(draw, key=lambda x: x[0])[1]
                             for draw in product(events, repeat=n))
            assert graded_selection(good, totals, n) == enumerated
    return {n: (graded_selection(a, totals, n), graded_selection(b, totals, n)) for n in (1, 8, 32)}


def verify_source(path, inputs):
    raw = path.read_bytes()
    meta = inputs["source"]
    assert len(raw) == meta["bytes"] and hashlib.sha256(raw).hexdigest() == meta["sha256"]
    projected = []
    for line in raw.splitlines():
        row = json.loads(line, parse_float=D)
        base = row["arms"]["base"]
        projected.append([row["seed"], row["task_id"], base["valid_mass"], base["endpoint_mass"]])
    assert len(projected) == meta["records"] and projected == inputs["rows"]


def check_page(source, name, rows):
    table = re.search(rf'<table[^>]+data-reward-selection="{name}"[^>]*>(.*?)</table>', source, re.S)
    assert table, name
    parsed = re.findall(r'<tr data-selection-n="(\d+)">(.*?)</tr>', table[1], re.S)
    assert [int(n) for n, _ in parsed] == list(rows), name
    for n, row in parsed:
        expected = [f"{float(value) * 100:.2f}" for value in rows[int(n)]]
        assert re.findall(r"<span>([\d.]+)%</span>", row) == expected, (name, n, expected)
        if name == "replay":
            assert re.findall(r'<progress value="([\d.]+)" max="100"', row) == expected, (name, n)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="also verify against the archived probabilities.jsonl")
    parser.add_argument("--preview", action="store_true", help="print computed rows before checking the page")
    args = parser.parse_args()
    inputs = json.loads(INPUTS.read_text(), parse_float=D)
    if args.source:
        verify_source(args.source, inputs)
    values = {"replay": replay(inputs["rows"]), "toy": score_tail(inputs["toy"])}
    if not args.preview:
        source = PAGE.read_text()
        for name, rows in values.items():
            check_page(source, name, rows)
    for name, rows in values.items():
        for n, vals in rows.items():
            print(name, n, *(f"{100 * float(value):.2f}%" for value in vals))
    print(f"{'Computed' if args.preview else 'Verified'} {len(inputs['rows'])} task/seed rows and {sum(map(len, values.values()))} budget readouts")


if __name__ == "__main__":
    main()
