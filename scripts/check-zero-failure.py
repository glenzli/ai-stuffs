"""Verify one-sided zero-failure upper limits and minimal fixed sample designs."""

from fractions import Fraction
import json
from math import ceil, expm1, log, log1p
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / "docs/evidence/zero-failure/inputs.json"
PAGE = ROOT / "src/content/model-evaluation.html"


def upper_limit(trials, alpha):
    return -expm1(log(alpha) / trials)


def minimum_trials(limit, alpha):
    n = ceil(log(alpha) / log1p(-limit))
    # Verify the adjacent sample sizes without any floating-point rounding.
    assert (1 - limit) ** n <= alpha < (1 - limit) ** (n - 1)
    return n


def cell_text(rows):
    return {name: re.findall(r"<td>([^<]+)</td>", body) for name, body in rows}


def verify():
    spec = json.loads(INPUTS.read_text())
    alpha = Fraction(spec["alpha"])
    limits = {str(n): upper_limit(n, alpha) for n in spec["zero_failure_sample_sizes"]}
    designs = {row["id"]: minimum_trials(Fraction(row["limit"]), alpha / row["slices"])
               for row in spec["target_designs"]}
    source = PAGE.read_text()
    sample_rows = re.findall(r'<tr data-zero-n="(\d+)">(.*?)</tr>', source, re.S)
    design_rows = re.findall(r'<tr data-zero-design="([a-z-]+)">(.*?)</tr>', source, re.S)
    assert [name for name, _ in sample_rows] == list(limits)
    assert [name for name, _ in design_rows] == list(designs)
    assert cell_text(sample_rows) == {n: [f"{value:.8%}"] for n, value in limits.items()}
    assert cell_text(design_rows) == {name: [f"{count:,}"] for name, count in designs.items()}

    prompts = spec["shared_outcomes"]["independent_prompts"]
    copies = spec["shared_outcomes"]["copies_per_prompt"]
    # Copying the outcomes adds observations but no independent events.
    probability = Fraction(1, 100)
    observed = (1 - probability) ** prompts
    assert observed > (1 - probability) ** (prompts * copies)
    assert limits[str(prompts)] > limits[str(prompts * copies)]
    print(json.dumps({"upper_limits": limits, "minimum_independent_samples": designs,
                      "correlated_example": {"trials_written": prompts * copies, "independent_outcomes": prompts}},
                     ensure_ascii=False))


if __name__ == "__main__":
    verify()
