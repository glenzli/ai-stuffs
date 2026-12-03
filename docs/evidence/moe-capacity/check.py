"""Check the MoE route counts and pinned Switch benchmark arithmetic offline."""

from collections import Counter
from fractions import Fraction
from itertools import product
from math import ceil, comb
from pathlib import Path
import json
import re

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
inputs = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
page = (ROOT / "src/content/architecture-variants.html").read_text(encoding="utf-8")
experts = tuple(inputs["experts"])
factor = Fraction(inputs["capacityFactor"])


def overflow(counts, capacity):
    """Count fixed assignments rejected because their expert is full."""
    return sum(max(counts[expert] - capacity, 0) for expert in experts)


def display_counts(counts):
    return "(" + ", ".join(str(counts[expert]) for expert in experts) + ")"


def evaluate_groups(groups):
    counts = [Counter(group) for group in groups]
    capacities = [ceil(factor * len(group) / len(experts)) for group in groups]
    grouped = sum(overflow(count, capacity) for count, capacity in zip(counts, capacities))
    pooled_counts = sum(counts, Counter())
    pooled = overflow(pooled_counts, sum(capacities))
    assert pooled <= grouped
    return [*map(display_counts, counts), display_counts(pooled_counts),
            f"{grouped} / {pooled_counts.total()}", str(pooled)]


def check_page_value(attribute, value):
    match = re.search(rf"<strong {attribute}>([^<]+)</strong>", page)
    assert match is not None and match.group(1) == str(value), attribute


def main():
    table = re.search(r"<table data-moe-capacity[^>]*>.*?<tbody>(.*?)</tbody>", page, re.S)
    assert table is not None
    rows = [
        re.findall(r"<td>([^<]*)</td>", row)
        for row in re.findall(r"<tr>(.*?)</tr>", table.group(1), re.S)
    ]
    expected_rows = [
        [example["label"], *evaluate_groups(example["groups"])]
        for example in inputs["examples"]
    ]
    assert rows == expected_rows, (rows, expected_rows)
    for label, group1, group2, total, grouped, pooled in expected_rows:
        print(f"{label}：{group1}, {group2} -> 全局 {total}；分组溢出 {grouped}，合用槽位溢出 {pooled}")

    example = inputs["independentExample"]
    size, capacity = example["tokens"], example["capacity"]
    probability = Fraction(1, len(experts))
    binomial = len(experts) * sum(
        (count - capacity) * comb(size, count)
        * probability**count * (1 - probability)**(size - count)
        for count in range(capacity + 1, size + 1)
    )
    number_of_routes = len(experts)**size
    exhaustive = Fraction(
        sum(overflow(Counter(route), capacity) for route in product(experts, repeat=size)),
        number_of_routes,
    )
    assert binomial == exhaustive
    rate = f"{float(100 * binomial / size):.2f}%"
    check_page_value("data-moe-expected", binomial)
    check_page_value("data-moe-expected-rate", rate)
    print(f"枚举 {number_of_routes} 种独立均匀路由：期望溢出 {binomial}，比例 {rate}")

    source = inputs["switchTable1"]
    table = re.search(r"<table data-moe-switch-table[^>]*>.*?<tbody>(.*?)</tbody>", page, re.S)
    assert table is not None
    measured_rows = [
        re.findall(r"<(?:th|td)\b[^>]*>([^<]+)</(?:th|td)>", row)
        for row in re.findall(r"<tr>(.*?)</tr>", table[1], re.S)
    ]
    columns = ("capacityFactor", "examplesPerSecond", "negLogPerplexityAt100k", "timeToThresholdHours")
    assert measured_rows == [[str(row[column]) for column in columns] for row in source["rows"]]
    check_page_value("data-moe-switch-threshold", source["qualityThreshold"])

    before, after = source["rows"][0], source["rows"][-1]
    initial, final = before["examplesPerSecond"], after["examplesPerSecond"]
    gain = f"{float(100 * Fraction(final - initial, initial)):.1f}%"
    initial_hours = Fraction(before["timeToThresholdHours"])
    final_hours = Fraction(after["timeToThresholdHours"])
    time_saved = f"{float(100 * (initial_hours - final_hours) / initial_hours):.1f}%"
    check_page_value("data-moe-throughput-gain", gain)
    check_page_value("data-moe-threshold-time-gain", time_saved)
    assert source["url"] in page
    print(f"Switch-Base 表 1 的三行均与页面一致，吞吐增加 {gain}，到阈值的时间缩短 {time_saved}。")


if __name__ == "__main__":
    main()
