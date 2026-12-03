"""Verify the data-reuse examples against the rounded JMLR fit."""

from decimal import Decimal, localcontext
import json
from pathlib import Path
import re


PAGE = Path(__file__).resolve().parents[3] / "src/content/scaling-laws.html"
REPEAT_SCALE = Decimal("15.4")
DATA_EXPONENT = Decimal("0.35")
POOL = Decimal(100)  # Quantities here are in millions of token positions.
PASSES = (1, 4, 16, 32)


def effective_tokens(processed, capacity):
    unique = min(processed, capacity)
    repeats = processed / unique - 1
    return unique * (1 + REPEAT_SCALE * (1 - (-repeats / REPEAT_SCALE).exp()))


def calculate():
    retention = (-1 / REPEAT_SCALE).exp()
    first_repeat_gain = POOL * REPEAT_SCALE * (1 - retention)
    rows = {}
    for passes in PASSES:
        processed = POOL * passes
        effective = effective_tokens(processed, POOL)
        marginal = (-Decimal(passes - 1) / REPEAT_SCALE).exp()
        rows[str(passes)] = [
            str(passes),
            f"{processed:.0f}",
            f"{effective:.2f}",
            f"{effective / processed:.1%}",
            f"{marginal:.1%}",
        ]

        step = Decimal("0.000001")
        finite_difference = (effective_tokens(processed + step, POOL) - effective) / step
        assert abs(finite_difference - marginal) < Decimal("1e-9")
        repeated_gain = sum(first_repeat_gain * retention**r for r in range(passes - 1))
        assert abs(effective - POOL - repeated_gain) < Decimal("1e-32")

    half_passes = 1 + REPEAT_SCALE * Decimal(2).ln()
    assert abs((-(half_passes - 1) / REPEAT_SCALE).exp() - Decimal("0.5")) < Decimal("1e-37")
    ceiling = POOL * (1 + REPEAT_SCALE)
    assert 0 < ceiling - effective_tokens(POOL * 1001, POOL) < Decimal("1e-24")

    matched_budget = POOL * 4
    repeated = effective_tokens(matched_budget, POOL)
    fresh = effective_tokens(matched_budget, matched_budget)
    assert repeated < effective_tokens(matched_budget, POOL * 2) < fresh == matched_budget
    assert effective_tokens(matched_budget, matched_budget * 2) == fresh
    readouts = {
        "scale": str(REPEAT_SCALE),
        "half-passes": f"{half_passes:.2f}",
        "pool": f"{POOL / 100:.0f}",
        "matched-budget": f"{matched_budget / 100:.0f}",
        "matched-reuse": f"{repeated / 100:.4f}",
        "beta": str(DATA_EXPONENT),
        "data-term-increase": f"{(fresh / repeated) ** DATA_EXPONENT - 1:.2%}",
    }
    return rows, readouts


def verify():
    with localcontext() as context:
        context.prec = 40
        rows, readouts = calculate()
    source = PAGE.read_text(encoding="utf-8")
    page_rows = re.findall(r'<tr data-reuse-case="(\d+)">(.*?)</tr>', source, re.S)
    assert [case for case, _ in page_rows] == list(rows), "table rows"
    for case, row in page_rows:
        cells = re.findall(r'<(?:th scope="row"|td)>([^<]+)</(?:th|td)>', row)
        assert cells == rows[case], f"table row {case}: {cells} != {rows[case]}"
    page_readouts = re.findall(r'data-reuse-readout="([a-z-]+)">([^<]+)</', source)
    assert len(page_readouts) == len(readouts) and dict(page_readouts) == readouts, "page readouts"
    print(json.dumps({"rows": rows, "readouts": readouts}, indent=2))


if __name__ == "__main__":
    verify()
