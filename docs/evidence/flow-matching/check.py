"""Recompute the covariance table and integrate the Gaussian flow example."""

import math
import re
from fractions import Fraction
from pathlib import Path


TIMES = tuple(Fraction(index, 4) for index in range(5))


def gaussian_moments(time, endpoint_covariance):
    """Return Var(X_t), Cov(X_t, U), and Var(U) for unit-variance endpoints."""
    start_weight = 1 - time
    variance = start_weight**2 + time**2 + 2 * start_weight * time * endpoint_covariance
    velocity_covariance = start_weight * (endpoint_covariance - 1) + time * (1 - endpoint_covariance)
    target_variance = 2 * (1 - endpoint_covariance)
    return variance, velocity_covariance, target_variance


def integrate_unit_trajectory(endpoint_covariance, steps=8192):
    """Integrate dY/dt = u_t(Y) from Y_0=1 with the explicit midpoint method."""
    assert steps % 4 == 0
    step = 1 / steps
    position = 1.0
    checkpoints = [position]

    def velocity(time, state):
        variance = (1 - time) ** 2 + time**2 + 2 * time * (1 - time) * endpoint_covariance
        return (2 * time - 1) * (1 - endpoint_covariance) * state / variance

    for index in range(steps):
        time = index * step
        midpoint = position + step * velocity(time, position) / 2
        position += step * velocity(time + step / 2, midpoint)
        if (index + 1) % (steps // 4) == 0:
            checkpoints.append(position)
    return checkpoints


def read_displayed_rows():
    page_path = Path(__file__).resolve().parents[3] / "src/content/generation-mechanisms.html"
    html = page_path.read_text(encoding="utf-8")
    table = re.search(r"<table data-flow-matching>(.*?)</table>", html, re.DOTALL)[1]
    cells = r"([−\d/]+)"
    rows = re.findall(rf'<th scope="row">{cells}</th><td>{cells}</td><td>{cells}</td><td>{cells}</td>', table)
    return [tuple(Fraction(value.replace("−", "-")) for value in row) for row in rows]


def main():
    rows = read_displayed_rows()
    assert tuple(row[0] for row in rows) == TIMES
    same_positions = integrate_unit_trajectory(1)
    independent_positions = integrate_unit_trajectory(0)
    errors = []

    for index, (time, shown_same, shown_independent, shown_velocity) in enumerate(rows):
        same_variance, same_covariance, same_target_variance = gaussian_moments(time, 1)
        variance, covariance, target_variance = gaussian_moments(time, 0)
        velocity = covariance / variance
        assert shown_same == same_variance == 1
        assert same_covariance == same_target_variance == 0
        assert shown_independent == variance
        assert shown_velocity == velocity

        # The linear ODE rescales every initial value by this unit trajectory.
        assert same_positions[index] == 1.0
        position = independent_positions[index]
        error = abs(position - math.sqrt(variance))
        errors.append(error)
        assert error < 1e-7
        assert math.isclose(position**2, variance, rel_tol=0, abs_tol=1e-7)

        print(f"t={time}: same V={same_variance}; independent V={variance}, u_t(1)={velocity}, Y_t={position:.9f}")
        if time == Fraction(1, 2):
            conditional_variance = target_variance - covariance**2 / variance
            assert variance == Fraction(1, 2)
            assert covariance == 0 and conditional_variance == 2
            print(f"midpoint conditional label variance: {conditional_variance}")

    print(f"max ODE position error at checkpoints: {max(errors):.2e}")


if __name__ == "__main__":
    main()
