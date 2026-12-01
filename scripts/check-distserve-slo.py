"""Recalculate attainment, rate choices and simulator error from DistServe Table 2."""

from decimal import Decimal
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs/evidence/distserve-slo/inputs.json"
PAGE = ROOT / "src/content/performance-analysis.html"


def run(spec):
    rows = [tuple(map(Decimal, row)) for row in spec["rows"]]
    threshold = Decimal(spec["attainment_target_percent"])
    table, simulator_errors = {}, []
    for rate, vllm, vllm_sim, distserve, distserve_sim in rows:
        table[str(rate)] = [f"{vllm:.1f}%", f"{distserve:.1f}%", f"{rate * vllm / 100:.4f}", f"{rate * distserve / 100:.4f}"]
        for real, simulated in ((vllm, vllm_sim), (distserve, distserve_sim)):
            delta = abs(simulated - real)
            simulator_errors.append((delta, delta * 100 / real))
    largest_delta = max(x for x, _ in simulator_errors)
    largest_relative_error = max(x for _, x in simulator_errors)
    passing = {"vllm": max(row[0] for row in rows if row[1] >= threshold),
               "distserve": max(row[0] for row in rows if row[3] >= threshold)}

    example = spec["joint_example"]
    issued = set(range(example["requests"]))
    first_token = issued - {example["first_token_miss"]}
    per_token = issued - {example["per_token_miss"]}
    joint = len(first_token & per_token)
    assert joint == len(first_token) + len(per_token) - len(issued)
    joint_percent = Decimal(100) * joint / len(issued)
    highlights = {"vllm-rate": str(passing["vllm"]), "distserve-rate": str(passing["distserve"]),
                  "absolute-error": f"{largest_delta:.1f}", "relative-error": f"{largest_relative_error:.2f}%",
                  "joint-minimum": f"{joint_percent:.0f}%"}
    return table, highlights


def verify():
    rows, highlights = run(json.loads(EVIDENCE.read_text()))
    source = PAGE.read_text()
    matches = re.findall(r'<tr data-distserve-rate="(\d+\.\d+)">(.*?)</tr>', source, re.S)
    assert [rate for rate, _ in matches] == list(rows)
    for rate, row in matches:
        assert re.findall(r"<td>([^<]+)</td>", row) == rows[rate], rate
    assert dict(re.findall(r'data-distserve-readout="([a-z-]+)">([^<]+)</', source)) == highlights
    print(json.dumps({"rows": rows, "readouts": highlights}, ensure_ascii=False))


if __name__ == "__main__":
    verify()
