"""Replay the retained inputs of a single-level checkpoint schedule."""

from itertools import accumulate, pairwise
from pathlib import Path
import re


PAGE = Path(__file__).resolve().parents[3] / "src/content/activation-checkpointing.html"
EXAMPLES = {
    "uniform": (8,) * 8,
    "uneven-eight": (12, 11, 10, 9, 8, 7, 6, 1),
    "uneven-eleven": (10, 9, 9, 8, 7, 6, 5, 4, 3, 2, 1),
}


def replay(lengths):
    """Count saved logical layer inputs and calls during the replay phase."""
    boundaries = list(accumulate(lengths, initial=0))
    starts = set(boundaries[:-1])
    saved = set()
    peak = 0
    extra_calls = 0

    for index in range(boundaries[-1]):
        if index in starts:
            saved.add(index)
            peak = max(peak, len(saved))

    for start, stop in reversed(list(pairwise(boundaries))):
        for index in range(start, stop - 1):
            assert index in saved
            saved.add(index + 1)
            extra_calls += 1
            peak = max(peak, len(saved))
        for index in range(stop - 1, start - 1, -1):
            saved.remove(index)

    assert not saved
    return peak, extra_calls


def compositions(layers):
    if layers == 0:
        yield ()
        return
    for first in range(1, layers + 1):
        for remaining in compositions(layers - first):
            yield (first, *remaining)


def verify_small_schedules():
    runs = 0
    for layers in range(1, 14):
        best_peak = {blocks: layers for blocks in range(1, layers + 1)}
        for lengths in compositions(layers):
            peak, extra_calls = replay(lengths)
            assert peak == max(block + size for block, size in enumerate(lengths))
            assert extra_calls == layers - len(lengths)
            best_peak[len(lengths)] = min(best_peak[len(lengths)], peak)
            runs += 1

        for blocks, peak in best_peak.items():
            for capacity in range(1, layers + 1):
                fits = capacity >= blocks and 2 * layers <= blocks * (2 * capacity - blocks + 1)
                assert (peak <= capacity) == fits
        least = min(best_peak.values())
        assert (least - 1) * least < 2 * layers <= least * (least + 1)
    return runs


def verify_page_examples():
    rows = re.findall(r'<tr data-checkpoint-plan="([a-z-]+)">(.*?)</tr>', PAGE.read_text(), re.S)
    assert [name for name, _ in rows] == list(EXAMPLES)
    for name, body in rows:
        lengths = EXAMPLES[name]
        assert sum(lengths) == 64
        peak, extra_calls = replay(lengths)
        cells = [cell.strip() for cell in re.findall(r"<td>([^<]+)</td>", body)]
        assert cells == ["、".join(map(str, lengths)), str(peak), str(extra_calls)]
        print(f"{name}: layers=64, peak={peak}, extra layer calls={extra_calls}")


if __name__ == "__main__":
    verify_page_examples()
    print(f"Checked {verify_small_schedules()} contiguous schedules.")
