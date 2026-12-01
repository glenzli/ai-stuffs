"""Compare one DPO update with shared and independent logits at matched margins."""

import json
import math
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs/evidence/dpo-displacement/inputs.json"
PAGE = ROOT / "src/content/posttraining-deep.html"


def measure(logits, beta, reference_gap):
    peak = max(logits)
    weights = [math.exp(x - peak) for x in logits]
    total = math.fsum(weights)
    probabilities = [w / total for w in weights]
    margin = beta * (logits[0] - logits[1] - reference_gap)
    loss = max(-margin, 0) + math.log1p(math.exp(-abs(margin)))
    return [*probabilities, margin, loss]


def shifted(logits, slopes, step):
    return [z + step * slope for z, slope in zip(logits, slopes, strict=True)]


def run(spec):
    assert spec["outcomes"] == ["chosen", "rejected", "other"]
    initial, slopes, beta = spec["initial_logits"], spec["shared_logit_slopes"], spec["beta"]
    reference = spec["reference_logits"]
    reference_gap = reference[0] - reference[1]
    baseline = measure(initial, beta, reference_gap)
    gap_derivative = -beta / (1 + math.exp(baseline[3]))
    scalar_derivative = gap_derivative * (slopes[0] - slopes[1])
    log_chosen_derivative = slopes[0] - math.fsum(p * slope for p, slope in zip(baseline[:3], slopes, strict=True))

    step = spec["finite_difference_step"]
    plus = measure(shifted(initial, slopes, step), beta, reference_gap)
    minus = measure(shifted(initial, slopes, -step), beta, reference_gap)
    assert math.isclose((plus[-1] - minus[-1]) / (2 * step), scalar_derivative, abs_tol=1e-9)
    assert math.isclose((math.log(plus[0]) - math.log(minus[0])) / (2 * step), log_chosen_derivative, abs_tol=1e-9)

    theta_step = -spec["shared_learning_rate"] * scalar_derivative
    logits_shared = shifted(initial, slopes, theta_step)
    logits_independent = shifted(initial, [gap_derivative, -gap_derivative, 0], -spec["independent_learning_rate"])
    shared = measure(logits_shared, beta, reference_gap)
    independent = measure(logits_independent, beta, reference_gap)
    assert shared[3:] == independent[3:] and shared[-1] < baseline[-1]
    assert shared[0] < baseline[0] < independent[0]
    assert shared[1] < baseline[1] and shared[2] > baseline[2]
    return {"initial": baseline, "shared": shared, "independent": independent}, theta_step, log_chosen_derivative


def verify():
    rows, step, derivative = run(json.loads(EVIDENCE.read_text()))
    html = PAGE.read_text()
    published_rows = re.findall(r'<tr data-dpo-displacement="([a-z]+)">(.*?)</tr>', html, re.S)
    assert [case for case, _ in published_rows] == list(rows)
    for case, row in published_rows:
        assert re.findall(r"<td>([^<]+)</td>", row) == [f"{x:.6f}" for x in rows[case]], case
    print(json.dumps({"rows": rows, "shared_theta_step": step, "initial_log_chosen_derivative": derivative}, ensure_ascii=False))


if __name__ == "__main__":
    verify()
