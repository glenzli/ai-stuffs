"""Check the finite rank rule and both conformal coverage readouts exactly."""

from fractions import Fraction
from math import ceil, comb, inf
from pathlib import Path
import re


PAGE = Path(__file__).resolve().parents[3] / "src/content/uncertainty-calibration.html"
ALPHA = Fraction(1, 10)
CALIBRATION_SIZE = 9
CALIBRATION_RARE = Fraction(1, 10)
COMMON, RARE = Fraction(1, 10), Fraction(9, 10)


def threshold(calibration, alpha):
    n = len(calibration)
    order = ceil((n + 1) * (1 - alpha))
    return inf if order > n else sorted(calibration)[order - 1]


def accepted_by_rank(all_scores, alpha):
    return sum(
        trial <= threshold(all_scores[:i] + all_scores[i + 1:], alpha)
        for i, trial in enumerate(all_scores)
    )


def coverage(new_rare):
    common_covered = rare_covered = Fraction(0)
    for rare_count in range(CALIBRATION_SIZE + 1):
        common_count = CALIBRATION_SIZE - rare_count
        calibration = (COMMON,) * common_count + (RARE,) * rare_count
        weight = comb(CALIBRATION_SIZE, rare_count) * CALIBRATION_RARE**rare_count * (
            1 - CALIBRATION_RARE
        )**common_count
        cutoff = threshold(calibration, ALPHA)
        common_covered += weight * (COMMON <= cutoff)
        rare_covered += weight * (RARE <= cutoff)
    assert common_covered == 1
    assert rare_covered == 1 - (1 - CALIBRATION_RARE)**CALIBRATION_SIZE
    return (1 - new_rare) * common_covered + new_rare * rare_covered, rare_covered


def main():
    distinct_scores = tuple(range(CALIBRATION_SIZE + 1))
    assert accepted_by_rank(distinct_scores, ALPHA) == 9
    tied_scores = (COMMON,) * 8 + (RARE,) * 2
    assert accepted_by_rank(tied_scores, ALPHA) == 10
    assert threshold((COMMON,) * 8, ALPHA) == inf

    cases = {"same-mix": Fraction(1, 10), "rare-more": Fraction(1, 2)}
    source = PAGE.read_text(encoding="utf-8")
    rows = re.findall(r'<tr data-conformal-case="([^"]+)"><th scope="row">[^<]+</th>'
                      r'<td>([^<]+)</td><td>([^<]+)</td><td>([^<]+)</td></tr>', source)
    assert [name for name, *_ in rows] == list(cases)
    for name, shown_mix, shown_overall, shown_rare in rows:
        mix = cases[name]
        overall, rare = coverage(mix)
        assert shown_mix == f"{float(mix):.0%}"
        assert shown_overall == f"{float(overall):.2%}"
        assert shown_rare == f"{float(rare):.2%}"
        assert rare < 1 - ALPHA
        assert (overall >= 1 - ALPHA) == (mix == CALIBRATION_RARE)
        print(f"{name}: coverage {shown_overall}; rare-group coverage {shown_rare}")
    print("Verified the distinct and tied rank cases and the all-label fallback.")


if __name__ == "__main__":
    main()
