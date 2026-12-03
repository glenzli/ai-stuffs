"""Recompute Top-k KL objectives and verify the published comparison."""

from fractions import Fraction
from math import exp, fsum, inf, isclose, log
from pathlib import Path
import re


PAGE = Path(__file__).resolve().parents[3] / "src/content/distillation-data.html"
HEAD_SIZE = 2


def probabilities(*hundredths):
    assert sum(hundredths) == 100
    return tuple(Fraction(value, 100) for value in hundredths)


def kl(p, q):
    terms = []
    for teacher, student in zip(p, q):
        if teacher > 0:
            if student == 0:
                return inf
            terms.append(float(teacher) * log(teacher / student))
    return fsum(terms)


def bucket(distribution):
    return (*distribution[:HEAD_SIZE], sum(distribution[HEAD_SIZE:]))


def conditional(distribution):
    mass = sum(distribution)
    return tuple(value / mass for value in distribution)


def objectives(p, q):
    p_head, q_head = p[:HEAD_SIZE], q[:HEAD_SIZE]
    p_mass, q_mass = sum(p_head), sum(q_head)
    head = kl(conditional(p_head), conditional(q_head))
    mass = kl((p_mass, 1 - p_mass), (q_mass, 1 - q_mass))
    coarse = kl(bucket(p), bucket(q))
    assert isclose(coarse, mass + p_mass * head, abs_tol=1e-12)

    full = kl(p, q)
    if p_mass == 1:
        assert isclose(full, coarse, abs_tol=1e-12)
    elif q_mass == 1:
        assert full == coarse == inf
    else:
        tail = kl(conditional(p[HEAD_SIZE:]), conditional(q[HEAD_SIZE:]))
        assert isclose(full, coarse + (1 - p_mass) * tail, abs_tol=1e-12)
    return head, coarse, full


def perturbed_probability(q, index, step):
    weights = list(q)
    weights[index] *= exp(step)
    normalizer = fsum(weights)
    return tuple(weight / normalizer for weight in weights)


def verify_gradients(p, q):
    p_tail, q_tail = bucket(p)[-1], bucket(q)[-1]
    full_gradient = tuple(student - teacher for teacher, student in zip(p, q))
    bucket_gradient = (
        *full_gradient[:HEAD_SIZE],
        *(student * (1 - p_tail / q_tail) for student in q[HEAD_SIZE:]),
    )
    step = 1e-5
    for index, (full, coarse) in enumerate(zip(full_gradient, bucket_gradient)):
        plus = perturbed_probability(q, index, step)
        minus = perturbed_probability(q, index, -step)
        numerical_full = (kl(p, plus) - kl(p, minus)) / (2 * step)
        numerical_coarse = (kl(bucket(p), bucket(plus)) - kl(bucket(p), bucket(minus))) / (2 * step)
        assert isclose(numerical_full, full, abs_tol=1e-9)
        assert isclose(numerical_coarse, coarse, abs_tol=1e-9)
    return full_gradient, bucket_gradient


def verify():
    teacher = probabilities(60, 20, 2, 18)
    examples = {
        "tail-split": probabilities(60, 20, 18, 2),
        "tail-mass": probabilities(45, 15, 4, 36),
    }
    html = PAGE.read_text(encoding="utf-8")
    teacher_label = "(" + ", ".join(f"{float(value):.2f}" for value in teacher) + ")"
    assert f"教师概率固定为 {teacher_label}" in html
    rows = re.findall(r'<tr data-distill-tail-case="([a-z-]+)">(.*?)</tr>', html, re.S)
    assert [case for case, _ in rows] == list(examples)
    for case, row in rows:
        student = examples[case]
        head, coarse, full = objectives(teacher, student)
        student_label = "(" + ", ".join(f"{float(value):.2f}" for value in student) + ")"
        published = re.findall(r"<td>([^<]+)</td>", row)
        assert published == [student_label, *(f"{loss:.4f}" for loss in (head, coarse, full))], case
        full_gradient, bucket_gradient = verify_gradients(teacher, student)
        if case == "tail-split":
            assert head == coarse == 0
            assert isclose(full, Fraction(4, 25) * log(9))
            assert full_gradient[2:] == (Fraction(4, 25), -Fraction(4, 25))
            assert bucket_gradient == (0, 0, 0, 0)
        else:
            assert head == 0 < coarse
            assert isclose(coarse, full)
        print(f"{case}: head={head:.4f}, bucket={coarse:.4f}, full={full:.4f}")

    no_teacher_tail = objectives(probabilities(75, 25, 0, 0), teacher)
    assert isclose(no_teacher_tail[1], no_teacher_tail[2])
    assert objectives(teacher, probabilities(75, 25, 0, 0))[1:] == (inf, inf)
    assert objectives(teacher, probabilities(60, 20, 20, 0)) == (0, 0, inf)
    print("Verified both KL decompositions, 16 gradient components, and 3 zero-support cases.")


if __name__ == "__main__":
    verify()
