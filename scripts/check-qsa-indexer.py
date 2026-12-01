"""Check causal block selection, fixed-support KL and the attention output bound."""

import argparse
from fractions import Fraction
from itertools import combinations, product
import json
import math
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / "docs/evidence/qsa-indexer/inputs.json"
PAGE = ROOT / "src/content/architecture-variants.html"


def normalize(weights):
    total = math.fsum(weights)
    assert total > 0 and all(w >= 0 for w in weights)
    return [w / total for w in weights]


def block_mask(scores, query, block_size, budget):
    complete = (query + 1) // block_size
    eligible = tuple(range(complete))
    block_budget = math.ceil(budget / block_size)
    selected = sorted(eligible, key=lambda b: (-scores[b], b))[:block_budget]
    positions = [j for block in selected for j in range(block * block_size, (block + 1) * block_size)][:budget]
    tail = tuple(range(complete * block_size, query + 1))
    return eligible, tuple(selected), tuple(positions), tail


def loss_gradient(target, scores, support):
    p = normalize([target[j] for j in support])
    peak = max(scores[j] for j in support)
    q = normalize([math.exp(scores[j] - peak) for j in support])
    loss = math.fsum(a * math.log(a / b) for a, b in zip(p, q) if a)
    grad = [0.0] * len(scores)
    for j, a, b in zip(support, p, q):
        grad[j] = b - a
    return loss, grad, p, q


def verify_gradient(target, scores, support, step, tolerance):
    _, grad, _, _ = loss_gradient(target, scores, support)
    errors = []
    for j, analytic in enumerate(grad):
        above, below = scores[:], scores[:]
        above[j] += step
        below[j] -= step
        numeric = (loss_gradient(target, above, support)[0] - loss_gradient(target, below, support)[0]) / (2 * step)
        errors.append(abs(analytic - numeric))
    assert max(errors) < tolerance
    return errors


def l1(left, right):
    return sum(abs(x - y) for x, y in zip(left, right, strict=True))


def average(probabilities, values):
    return tuple(sum(w * x for w, x in zip(probabilities, column, strict=True)) for column in zip(*values))


def conditioned(probabilities, keep):
    mass = sum(probabilities[i] for i in keep)
    assert mass > 0
    return mass, [p / mass if i in keep else Fraction() for i, p in enumerate(probabilities)]


def verify_output_bound(spec):
    dense = list(map(Fraction, spec["dense_probabilities"]))
    changed = list(map(Fraction, spec["new_probabilities"]))
    keep = set(spec["retained_indices"])
    assert sum(dense) == sum(changed) == 1 and all(p >= 0 for p in [*dense, *changed])
    assert all(not p for i, p in enumerate(changed) if i not in keep)
    mass, dense_conditional = conditioned(dense, keep)
    values = spec["value_vectors"]
    diameter = max(l1(left, right) for left, right in combinations(values, 2))
    score_error = l1(average(dense, values), average(changed, values))
    score_bound = diameter * (1 - mass + mass * l1(dense_conditional, changed) / 2)
    assert diameter * (1 - mass) < score_error <= score_bound

    lattice = spec["grid_denominator"]
    points = [(Fraction(a, lattice), Fraction(b, lattice), Fraction(lattice-a-b, lattice))
              for a in range(lattice+1) for b in range(lattice-a+1)]
    values = spec["grid_value_vectors"]
    diameter = max(l1(left, right) for left, right in combinations(values, 2))
    outputs = [(point, average(point, values)) for point in points]
    for (p, p_average), (q, q_average) in product(outputs, repeat=2):
        assert l1(p_average, q_average) <= diameter * l1(p, q) / 2
    return {"score_error": float(score_error), "score_bound": float(score_bound), "grid_pairs": len(points) ** 2}


def example(inputs):
    case, r = inputs["coverage_case"], inputs["block_size"]
    token_mass = case["teacher_token_weights"]
    values = case["scalar_values"]
    assert len(token_mass) == len(values) == case["query"] + 1
    assert math.isclose(math.fsum(token_mass), 1)
    logits = [math.log(w) for w in case["indexer_exp_logits"]]
    eligible, selected, positions, tail = block_mask(logits, case["query"], r, case["token_budget"])
    pooled = normalize([max(token_mass[b*r:(b+1)*r]) for b in eligible])
    dense, _, _, _ = loss_gradient(pooled, logits, eligible)
    sparse, _, p_cond, q_cond = loss_gradient(pooled, logits, selected)
    teacher_kept = math.fsum(token_mass[j] for j in positions + tail)
    dense_value = math.fsum(w * x for w, x in zip(token_mass, values))
    selected_value = math.fsum(token_mass[j] * values[j] for j in positions + tail) / teacher_kept
    assert selected == (1, 2) and abs(sparse) < 1e-14 and dense > 3
    assert math.isclose(teacher_kept, 0.1) and math.isclose(dense_value, 0.9) and selected_value == 0
    dense_exact = [Fraction(str(w)) for w in token_mass]
    mass, conditional = conditioned(dense_exact, set(positions + tail))
    truncated_bound = (1 - mass) * (max(values) - min(values))
    scalar_vectors = [(x,) for x in values]
    assert l1(average(dense_exact, scalar_vectors), average(conditional, scalar_vectors)) == truncated_bound
    assert min(logits[j] for j in selected) - logits[0] > 2 * inputs["finite_difference_step"]
    errors = [e for support in (eligible, selected) for e in verify_gradient(
        pooled, logits, support, inputs["finite_difference_step"], inputs["finite_difference_absolute_tolerance"])]

    demo = inputs["tail_case"]
    _, kept, kept_tokens, visible_tail = block_mask(demo["indexer_scores"], demo["query"], r, demo["token_budget"])
    assert kept == selected and kept_tokens == (2, 3, 4, 5) and visible_tail == (6,)
    assert block_mask(demo["indexer_scores"], 0, r, 4) == ((), (), (), (0,))
    assert block_mask([1, 1], 3, r, 1) == ((0, 1), (0,), (0,), ())
    return {"dense_kl": dense, "sparse_kl": sparse, "teacher_token_mass": teacher_kept,
            "dense_value": dense_value, "selected_value": selected_value,
            "conditional_teacher": p_cond, "conditional_indexer": q_cond,
            "selected_blocks_zero_indexed": kept, "visible_tokens": kept_tokens + visible_tail,
            "finite_differences": len(errors), "max_gradient_error": max(errors),
            "truncated_bound": float(truncated_bound), **verify_output_bound(inputs["rescoring_case"])}


def verify_page(result):
    source = PAGE.read_text()
    expected = {key: f"{result[key]:.6f}" for key in ("dense_kl", "dense_value", "selected_value")}
    expected["sparse_kl"] = f"{abs(result['sparse_kl']):.6f}"  # Suppress the sign of roundoff about zero.
    expected["teacher_token_mass"] = f"{result['teacher_token_mass']:.0%}"
    expected.update({key: f"{result[key]:.2f}" for key in ("truncated_bound", "score_error", "score_bound")})
    expected["grid_pairs"] = str(result["grid_pairs"])
    values = "、".join(map(str, result["visible_tokens"]))
    expected["visible_tokens"] = values
    cells = re.findall(r'<(?:td|code) data-qsa-value="([a-z_]+)">([^<]+)</(?:td|code)>', source)
    assert len(cells) == len(expected) and dict(cells) == expected, (cells, expected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", action="store_true", help="print computed values before checking the page")
    args = parser.parse_args()
    results = example(json.loads(INPUTS.read_text()))
    if not args.preview:
        verify_page(results)
    print(json.dumps(results, ensure_ascii=False, indent=2))
