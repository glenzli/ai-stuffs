"""Recompute two logged mixtures and their fixed-weight loss decomposition."""

from fractions import Fraction
from pathlib import Path
import re


PAGE = Path(__file__).resolve().parents[3] / "src/content/training-failures.html"
# Each pair is (number of supervised tokens, exact sum of token NLLs).
BEFORE = {"A": (900, 900), "B": (100, 400)}
AFTER = {"A": (100, 90), "B": (900, 3420)}


def statistics(window):
    total_tokens = sum(n for n, _ in window.values())
    weights = {name: Fraction(n, total_tokens) for name, (n, _) in window.items()}
    means = {name: Fraction(total, n) for name, (n, total) in window.items()}
    return weights, means


def average(weights, means):
    return sum(weights[name] * means[name] for name in weights)


def main():
    source = PAGE.read_text(encoding="utf-8")
    old_weights, old_means = statistics(BEFORE)
    new_weights, new_means = statistics(AFTER)
    rows = re.findall(
        r'<tr data-loss-mixture="([^"]+)"><th scope="row">[^<]+</th>'
        r'<td>(\d+)</td><td>([^<]+)</td><td>(\d+)</td><td>([^<]+)</td></tr>', source
    )
    assert [name for name, *_ in rows] == list(BEFORE)
    for name, old_n, old_mean, new_n, new_mean in rows:
        assert int(old_n) == BEFORE[name][0] and Fraction(old_mean) == old_means[name]
        assert int(new_n) == AFTER[name][0] and Fraction(new_mean) == new_means[name]

    before = average(old_weights, old_means)
    after = average(new_weights, new_means)
    fixed = average(old_weights, new_means)
    within = sum(old_weights[name] * (new_means[name] - old_means[name]) for name in BEFORE)
    mix = sum((new_weights[name] - old_weights[name]) * new_means[name] for name in BEFORE)
    assert fixed == before + within and after == fixed + mix
    for window, reported in ((BEFORE, before), (AFTER, after)):
        assert reported == Fraction(sum(total for _, total in window.values()), sum(n for n, _ in window.values()))
    assert all(new_means[name] < old_means[name] for name in BEFORE)
    assert before < after

    raw = {"before": before, "after": after, "fixed": fixed}
    changes = {"change": after - before, "within": within, "mix": mix}
    readouts = {name: f"{float(value):.2f}" for name, value in raw.items()}
    readouts.update({name: f"{float(value):+.2f}".replace("-", "−") for name, value in changes.items()})
    shown = dict(re.findall(r'data-loss-readout="([^"]+)">([^<]+)</strong>', source))
    assert readouts == shown
    print(f"Raw loss: {shown['before']} → {shown['after']}; fixed mix: {shown['fixed']}")
    print(f"Total change {shown['change']} = within-source {shown['within']} + mix {shown['mix']}")


if __name__ == "__main__":
    main()
