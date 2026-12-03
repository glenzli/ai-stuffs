"""Recount usable prefix blocks and visible causal attention pairs."""
from pathlib import Path
import re


def count_by_enumeration(length, hit_blocks, block_size):
    retained = 0
    for index in range(hit_blocks):
        block_end = (index + 1) * block_size
        if block_end >= length:
            break
        retained = block_end
    visible = [(query, key) for query in range(length) for key in range(length)
               if key <= query]
    tail_pairs = sum(query >= retained for query, _ in visible)
    return retained, length - retained, len(visible), tail_pairs


def count_by_formula(length, hit_blocks, block_size):
    retained = block_size * min(hit_blocks, (length - 1) // block_size)
    tail = length - retained
    return (retained, tail, length * (length + 1) // 2,
            tail * retained + tail * (tail + 1) // 2)


def verify():
    root = Path(__file__).resolve().parents[3]
    page = (root / "src/content/inference-engine.html").read_text(encoding="utf-8")
    block_match = re.search(r'data-kv-tail-block-size="(\d+)"', page)
    assert block_match, "Missing fixed example block size"
    block_size = int(block_match[1])
    rows = re.findall(r'<tr data-kv-tail-example>(.*?)</tr>', page, re.S)
    assert len(rows) == 4
    for row in rows:
        values = re.findall(r'<(?:th|td)\b[^>]*>(\d+)</(?:th|td)>', row)
        length, hit_blocks, *expected = map(int, values)
        checked = count_by_enumeration(length, hit_blocks, block_size)
        assert checked == tuple(expected), (length, hit_blocks, checked, expected)
        assert checked == count_by_formula(length, hit_blocks, block_size)
        print(f"L={length}, H={hit_blocks}, B={block_size}: "
              f"reuse {checked[0]}, recalculate {checked[1]}, "
              f"visible pairs {checked[2]} -> {checked[3]}")

    cases = 0
    for length in range(1, 33):
        for size in (1, 2, 3, 4, 8, 16):
            for hits in range(length // size + 1):
                expected = count_by_enumeration(length, hits, size)
                calculated = count_by_formula(length, hits, size)
                assert expected == calculated, (length, size, hits, expected, calculated)
                cases += 1
    assert count_by_formula(1, 1, 1) == (0, 1, 1, 1)
    print(f"Four page rows and {cases} exhaustive small cases verified.")


if __name__ == "__main__":
    verify()
