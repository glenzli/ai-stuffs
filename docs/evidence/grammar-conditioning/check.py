"""Recompute and check the finite grammar example in the decoding page."""

import re
from fractions import Fraction
from pathlib import Path


EOS = "<EOS>"
BUDGET = 3
ZERO = Fraction(0)
ONE = Fraction(1)
ACCEPTED = {("a", "c"), ("b", "c")}
TRANSITIONS = {
    (): {"a": Fraction(2, 5), "b": Fraction(3, 5), "z": ZERO},
    ("a",): {"c": Fraction(9, 10), "d": Fraction(1, 10)},
    ("b",): {"c": Fraction(1, 10), "d": Fraction(9, 10)},
}


def is_terminal(prefix, budget):
    return prefix[-1:] == (EOS,) or len(prefix) == budget


def accepted(prefix):
    return prefix[-1:] == (EOS,) and prefix[:-1] in ACCEPTED


def base_step(prefix, _budget):
    return TRANSITIONS.get(prefix, {EOS: ONE})


def success_probability(prefix, budget):
    if is_terminal(prefix, budget):
        return Fraction(accepted(prefix))
    return sum(
        (
            probability * success_probability(prefix + (token,), budget)
            for token, probability in base_step(prefix, budget).items()
            if probability > 0
        ),
        ZERO,
    )


def mask_step(prefix, budget):
    allowed = {
        token: probability
        for token, probability in base_step(prefix, budget).items()
        if probability > 0 and success_probability(prefix + (token,), budget) > 0
    }
    total = sum(allowed.values(), ZERO)
    return {token: probability / total for token, probability in allowed.items()}


def conditional_step(prefix, budget):
    total = success_probability(prefix, budget)
    assert total > 0, "conditioning requires a positive success probability"
    return {
        token: probability * success_probability(prefix + (token,), budget) / total
        for token, probability in base_step(prefix, budget).items()
        if probability > 0
    }


def enumerate_paths(prefix, budget, step):
    if is_terminal(prefix, budget):
        yield prefix, ONE
        return
    for token, probability in step(prefix, budget).items():
        if probability > 0:
            for leaf, suffix_probability in enumerate_paths(prefix + (token,), budget, step):
                yield leaf, probability * suffix_probability


def verify_page(base, masked, conditioned, acceptance):
    page = Path(__file__).resolve().parents[3] / "src/content/decoding-algorithms.html"
    html = page.read_text(encoding="utf-8")
    rows = re.findall(
        r'<tr data-grammar-path="([a-z]+)">\s*<th scope="row"><code>([a-z]+)</code></th>(.*?)</tr>',
        html,
        re.S,
    )
    assert len(rows) == len(base)
    assert all(len(leaf) == BUDGET for leaf in base)
    assert {tuple(name) + (EOS,) for name, _, _ in rows} == set(base)
    givens = re.findall(r'<span data-grammar-given="([a-z]+)">([\d/]+)</span>', html)
    assert [name for name, _ in givens] == ["a", "b", "ac", "bc"]
    for name, value in givens:
        assert Fraction(value) == base_step(tuple(name[:-1]), BUDGET)[name[-1]]
    rendered_acceptance = re.findall(r"<strong data-grammar-acceptance>([\d/]+)</strong>", html)
    assert [Fraction(value) for value in rendered_acceptance] == [acceptance]

    for name, text, cells in rows:
        leaf = tuple(name) + (EOS,)
        valid, *probabilities = re.findall(r"<td>(.*?)</td>", cells, re.S)
        expected = (base[leaf], masked.get(leaf, ZERO), conditioned.get(leaf, ZERO))
        assert text == name
        assert valid == ("是" if accepted(leaf) else "否")
        assert tuple(Fraction(value) for value in probabilities) == expected, name
        print(f"{name}: p={expected[0]}, masked={expected[1]}, conditioned={expected[2]}")


def main():
    base = dict(enumerate_paths((), BUDGET, base_step))
    valid = {leaf: probability for leaf, probability in base.items() if accepted(leaf)}
    acceptance = sum(valid.values(), ZERO)
    direct_conditioning = {leaf: probability / acceptance for leaf, probability in valid.items()}

    masked = dict(enumerate_paths((), BUDGET, mask_step))
    conditioned = dict(enumerate_paths((), BUDGET, conditional_step))
    assert sum(base.values()) == sum(masked.values()) == sum(conditioned.values()) == ONE
    assert set(masked) == set(conditioned) == set(valid)
    assert conditioned == direct_conditioning
    assert success_probability((), BUDGET) == acceptance
    assert success_probability(("a",), BUDGET) == Fraction(9, 10)
    assert success_probability(("b",), BUDGET) == Fraction(1, 10)
    assert success_probability((), BUDGET - 1) == ZERO
    assert success_probability((EOS,), BUDGET) == ZERO
    assert max(masked, key=masked.get) == ("b", "c", EOS)
    assert max(conditioned, key=conditioned.get) == ("a", "c", EOS)

    verify_page(base, masked, conditioned, acceptance)
    print(f"acceptance: {acceptance}; all displayed probabilities verified")


if __name__ == "__main__":
    main()
