"""Calculate pairwise lifetime FLOP crossovers from published rounded inputs."""

from decimal import Decimal
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs/evidence/lifetime-flops/inputs.json"
PAGE = ROOT / "src/content/scaling-laws.html"


def run(spec):
    train_factor, infer_factor = Decimal(spec["training_factor"]), Decimal(spec["inference_factor"])
    unit = Decimal("1e4")  # Billion squared divided by 1e4 gives 1e22 FLOPs.

    def cost(model, volume):
        parameters, training_tokens = model
        return parameters * (train_factor * training_tokens + infer_factor * volume)

    values, training_costs = {}, {}
    for row in spec["rows"]:
        base = tuple(map(Decimal, row["base_n_d_b"]))
        small = tuple(map(Decimal, row["small_n_d_b"]))
        inference_tokens = Decimal(row["inference_tokens_b"])
        extra_training = cost(small, 0) - cost(base, 0)
        saving_per_token = infer_factor * (base[0] - small[0])
        assert extra_training > 0 and saving_per_token > 0
        crossover = extra_training / saving_per_token
        assert crossover >= 1 and cost(base, crossover) == cost(small, crossover)
        assert cost(base, crossover - 1) < cost(small, crossover - 1)
        assert cost(base, crossover + 1) > cost(small, crossover + 1)
        base_total, small_total = cost(base, inference_tokens), cost(small, inference_tokens)
        reduction = (base_total - small_total) * 100 / base_total
        values[row["id"]] = [f"{base_total / unit:.4f}", f"{small_total / unit:.4f}",
                              f"{crossover:.1f}", f"{reduction:.2f}%", row["paper_reduction_percent"] + "%"]
        training_costs[row["id"]] = (cost(base, 0) / unit, cost(small, 0) / unit)
        for calculated, published in zip((base_total, small_total), row["paper_flops"], strict=True):
            normalized = Decimal(published) / Decimal("1e18")
            assert abs(calculated - normalized) < normalized / 100

    unresolved = spec["unresolved_source_row"]
    model = tuple(map(Decimal, unresolved["small_n_d_b"]))
    assert Decimal(unresolved["smaller_parameters_as_printed"].rstrip("M")) / 1000 == model[0]
    reported = Decimal(unresolved["paper_flops"]) / Decimal("1e18")
    calculated = cost(model, Decimal(unresolved["inference_tokens_b"]))
    assert 99 < reported / calculated < 101
    full, smaller = training_costs["13b"]
    return values, {"base-train": f"{full:.4f}", "small-train": f"{smaller:.4f}",
                    "printed-cost": unresolved["paper_flops"], "from-printed-inputs": f"{calculated:.6f}e18"}


def verify():
    values, detail = run(json.loads(EVIDENCE.read_text()))
    source = PAGE.read_text()
    rows = re.findall(r'<tr data-lifetime-case="([a-z0-9]+)">(.*?)</tr>', source, re.S)
    assert [case for case, _ in rows] == list(values)
    for case, row in rows:
        assert re.findall(r"<td>([^<]+)</td>", row) == values[case], case
    assert dict(re.findall(r'data-lifetime-readout="([a-z-]+)">([^<]+)</', source)) == detail
    print(json.dumps({"rows": values, "detail": detail}, ensure_ascii=False))


if __name__ == "__main__":
    verify()
