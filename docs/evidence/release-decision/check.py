"""Recompute the release gate, post-release traffic mix, and archived retrieval comparison."""

from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
import math
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[3]
PAGE = ROOT / "src/content/model-evaluation.html"
PAIRS = ROOT / (
    "artifacts/evidence-audit-20261029034521Z/retrieval-comparison/"
    "retrieval-comparison/paired-test-flat-hit_at_10.json"
)
PAIRS_SHA256 = "e63addf2a04c82a108bb38e69fa2ab678da63ee3fc1673fe8e2b027f9e8f828f"

ALPHA = 0.05
MAIN_FLOOR = 0.02
SLICE_FLOOR = -0.01
TTFT_BUDGET_MS = 200
MAIN_COUNTS = (300, 8800, 900)  # Group differences of -1, 0, +1.
BASE_TRACE_MS = tuple(range(90, 180, 5))
CASES = (
    ("pass", (60, 1760, 180), (*BASE_TRACE_MS, 180, 340)),
    ("insufficient", (6, 176, 18), (*BASE_TRACE_MS, 180, 340)),
    ("regression", (200, 1760, 40), (*BASE_TRACE_MS, 180, 340)),
    ("latency", (60, 1760, 180), (*BASE_TRACE_MS, 220, 340)),
)
# Each pair is (correct answers, total requests), in short-answer and long-document order.
TRAFFIC_WINDOWS = {
    "baseline": ((72, 80), (12, 20)),
    "traffic-mix": ((36, 40), (36, 60)),
    "long-drop": ((36, 40), (30, 60)),
}


def paired_interval(counts, gates):
    losses, ties, wins = counts
    n = losses + ties + wins
    mean = Fraction(wins - losses, n)
    radius = math.sqrt(2 * math.log(2 * gates / ALPHA) / n)
    return mean, (max(-1, mean - radius), min(1, mean + radius))


def nearest_rank(samples, quantile):
    return sorted(samples)[math.ceil(quantile * len(samples)) - 1]


def decide(quality, ttft_p95):
    if any(upper < floor for (_, upper), floor in quality):
        return "不通过（质量）"
    if ttft_p95 is not None and ttft_p95 > TTFT_BUDGET_MS:
        return "不通过（时延）"
    if ttft_p95 is not None and all(lower >= floor for (lower, _), floor in quality):
        return "通过"
    return "证据不足"


def format_pp(value):
    return f"{100 * float(value):+.2f}".replace("-", "−")


def format_interval(interval):
    return "[" + ", ".join(map(format_pp, interval)) + "]"


def check_rows(source, attribute, expected):
    rows = re.findall(
        rf'<tr {attribute}="([^"]+)"><th scope="row">[^<]+</th>(.*?)</tr>',
        source,
        re.DOTALL,
    )
    assert [key for key, _ in rows] == list(expected), attribute
    for key, cells in rows:
        assert re.findall(r"<td>([^<]+)</td>", cells) == expected[key], key
        print(f"{key}: " + " | ".join(expected[key]))


def replay_gate(source):
    expected = {}
    _, main = paired_interval(MAIN_COUNTS, 2)
    for key, slice_counts, trace in CASES:
        mean, critical = paired_interval(slice_counts, 2)
        ttft = nearest_rank(trace, 0.95)
        outcome = decide(((main, MAIN_FLOOR), (critical, SLICE_FLOOR)), ttft)
        expected[key] = [
            f"{sum(slice_counts):,}", format_interval(main), format_pp(mean),
            format_interval(critical), str(ttft), outcome,
        ]
    check_rows(source, "data-release-case", expected)
    boundary = ((0.02, 0.02), MAIN_FLOOR), ((-0.01, -0.01), SLICE_FLOOR)
    assert decide(boundary, TTFT_BUDGET_MS) == "通过"
    assert decide(boundary, None) == "证据不足"
    assert decide((((-0.03, 0.02), SLICE_FLOOR),), 180) == "证据不足"
    assert decide((((-0.03, -0.011), SLICE_FLOOR),), 180) == "不通过（质量）"


def replay_traffic_mix(source):
    baseline = TRAFFIC_WINDOWS["baseline"]
    baseline_total = sum(requests for _, requests in baseline)
    weights = [Fraction(requests, baseline_total) for _, requests in baseline]
    expected = {}
    for key, counts in TRAFFIC_WINDOWS.items():
        correct_total = sum(correct for correct, _ in counts)
        total = sum(requests for _, requests in counts)
        observed = Fraction(correct_total, total)
        rates = [Fraction(correct, requests) for correct, requests in counts]
        at_baseline_mix = sum(weight * rate for weight, rate in zip(weights, rates, strict=True))
        expected[key] = [
            *(f"{correct}/{requests}" for correct, requests in counts),
            f"{float(observed):.0%}",
            f"{float(at_baseline_mix):.0%}",
        ]
    check_rows(source, "data-release-window", expected)


def replay_archive(source):
    data = PAIRS.read_bytes()
    assert sha256(data).hexdigest() == PAIRS_SHA256
    rows = json.loads(data)["rows"]
    assert len({row["id"] for row in rows}) == len(rows)
    sizes = Counter(row["group"] for row in rows)
    assert set(sizes.values()) == {2}
    old, new = (sum(row[key] for row in rows) for key in ("old", "new"))
    delta = Fraction(new - old, len(rows))
    noticed = dict(re.findall(r'data-release-retrieval="([^"]+)">([^<]+)</span>', source))
    assert noticed == {
        "questions": str(len(rows)),
        "groups": str(len(sizes)),
        "flat": str(old),
        "rrf": str(new),
        "delta": format_pp(delta),
    }
    print(f"archive: {old}/{len(rows)} → {new}/{len(rows)}, {len(sizes)} groups, {format_pp(delta)} pp")


def main():
    source = PAGE.read_text(encoding="utf-8")
    replay_gate(source)
    replay_traffic_mix(source)
    replay_archive(source)


if __name__ == "__main__":
    main()
