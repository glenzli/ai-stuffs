"""Recalculate the tabulated and integrated variances for the CFG example."""

import math
import re
from fractions import Fraction
from pathlib import Path


def guided_precision(time, guidance):
    return (1 - guidance) / (2 + time) + guidance / (1 + time)


def reverse_variance(guidance, steps=256):
    """Integrate dB/dt = precision(t) * B from the matching r_1."""
    step = -1 / steps
    variance = 1 / guided_precision(1.0, guidance)
    for index in range(steps):
        time = 1 + index * step
        start = guided_precision(time, guidance) * variance
        midpoint = guided_precision(time + step / 2, guidance)
        first_middle = midpoint * (variance + step * start / 2)
        second_middle = midpoint * (variance + step * first_middle / 2)
        end = guided_precision(time + step, guidance) * (variance + step * second_middle)
        variance += step * (start + 2 * first_middle + 2 * second_middle + end) / 6
    return variance


def main():
    root = Path(__file__).resolve().parents[3]
    page = (root / "src/content/generation-mechanisms.html").read_text(encoding="utf-8")
    table = re.search(r"<table data-cfg-marginals>(.*?)</table>", page, re.DOTALL)[1]
    displayed_rows = re.findall(r"<td>(\d+)</td><td>([\d/]+)</td><td>([\d/]+)</td>", table)
    assert [int(row[0]) for row in displayed_rows] == [0, 1, 2]

    start_target = 1 / guided_precision(Fraction(0), 2)
    for raw_time, combined, noised in displayed_rows:
        time = Fraction(raw_time)
        expected_combined = 1 / guided_precision(time, 2)
        assert expected_combined == time + 2 / (time + 3)
        assert Fraction(combined) == expected_combined
        assert Fraction(noised) == start_target + time
        print(f"t={raw_time}: combine {combined}; add noise to r_0 {noised}")

    displayed_endpoint = Fraction(re.search(r"data-cfg-ode-variance>([\d/]+)<", page)[1])
    inverse_variance_integral_factor = Fraction(3, 2) / 2**2
    exact_endpoint = 1 / guided_precision(Fraction(1), 2) * inverse_variance_integral_factor
    assert displayed_endpoint == exact_endpoint == Fraction(9, 16)
    assert exact_endpoint != start_target
    assert math.isclose(reverse_variance(2), exact_endpoint, abs_tol=1e-10, rel_tol=0)

    for guidance, base in ((0, 2), (1, 1)):
        for time in map(Fraction, (0, 1, 2)):
            assert 1 / guided_precision(time, guidance) == base + time
        assert math.isclose(reverse_variance(guidance), base, abs_tol=1e-10, rel_tol=0)

    print(f"ODE endpoint {exact_endpoint}; instantaneous r_0 variance {start_target}")
    print("Both control settings and all displayed values verified.")


if __name__ == "__main__":
    main()
