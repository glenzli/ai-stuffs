"""Recalculate five fixed examples and optionally check both built editions."""
import argparse
from decimal import Decimal
from fractions import Fraction
from html.parser import HTMLParser
import json
from math import exp
from pathlib import Path


PAGES = {
    "mflash": "inference-engine.html",
    "nsd": "architecture-variants.html",
    "reversal": "reasoning-compute.html",
    "qwen": "model-case-studies.html",
    "molmo": "multimodal.html",
}


def decimal(value):
    return format((Decimal(value.numerator) / Decimal(value.denominator)).normalize(), "f").replace("-", "−")


def dot(left, right):
    return sum(x * y for x, y in zip(left, right, strict=True))


def mflash_readouts(case):
    layout = case["published_layout"]
    dimensions = layout["rotary_key_dimensions"] + layout["shared_nonrotary_dimensions"]
    block_bytes = layout["tokens_per_block"] * dimensions * layout["bits_per_element"] // 8
    toy = case["toy"]
    balanced = toy["balanced_misses"]
    skewed = toy["skewed_misses"]
    if sum(balanced) != sum(skewed):
        raise ValueError("The SSD schedules must transfer the same number of blocks")
    values = {
        "block-bytes": str(block_bytes),
        "transfer-kib": decimal(Fraction(sum(balanced) * block_bytes, 1024)),
    }
    for name, queues in [("balanced", balanced), ("skewed", skewed)]:
        finish = max(count * toy["ticks_per_block"] for count in queues)
        values[name + "-finish"] = str(finish)
        values[name + "-stall"] = str(max(0, finish - toy["fetch_window_ticks"]))
    return values | case["reported"]["output_thousands_of_tokens_per_second"]


def paged_writes(writes, step_size):
    pages = {}
    steps = []
    for weights, direction, target in writes:
        zero = [Fraction(0)] * len(direction)
        prediction = sum(weight * dot(pages.get(page, zero), direction) for page, weight in weights.items())
        correction = step_size * (target - prediction)
        for page, weight in weights.items():
            pages[page] = [old + weight * key * correction for old, key in zip(pages.get(page, zero), direction, strict=True)]
        readout = sum(weight * dot(pages[page], direction) for page, weight in weights.items())
        steps.append((prediction, correction, readout))
    return pages, steps


def triangular_writes(writes, step_size):
    def overlap(first, second):
        page_overlap = sum(first[0][page] * second[0][page] for page in first[0].keys() & second[0].keys())
        return page_overlap * dot(first[1], second[1])

    coefficients = []
    steps = []
    for index, write in enumerate(writes):
        prediction = sum(overlap(write, prior) * coefficient for prior, coefficient in zip(writes[:index], coefficients, strict=True))
        correction = step_size * (write[2] - prediction)
        coefficients.append(correction)
        steps.append((prediction, correction, prediction + overlap(write, write) * correction))
    pages = {
        page: [sum(weights.get(page, 0) * direction[row] * coefficient
                   for (weights, direction, _), coefficient in zip(writes, coefficients, strict=True))
               for row in range(len(writes[0][1]))]
        for page in sorted({page for weights, _, _ in writes for page in weights})
    }
    return pages, steps


def nsd_readouts(case):
    toy = case["toy"]
    writes = [({page: Fraction(weight) for page, weight in write["pages"].items()}, write["direction"], write["target"])
              for write in toy["writes"]]
    step = Fraction(toy["step_size"])
    for weights, direction, _ in writes:
        if sum(weight**2 for weight in weights.values()) != 1 or dot(direction, direction) != 1:
            raise ValueError("Expected unit-normalized write weights and local keys")
    state, measurements = paged_writes(writes, step)
    if triangular_writes(writes, step) != (state, measurements):
        raise ValueError("Paged recurrence and triangular solve disagree")
    weights, _, target = writes[1]
    perpendicular = [writes[0], (weights, toy["orthogonal_second_direction"], target)]
    _, perpendicular_steps = paged_writes(perpendicular, step)
    if perpendicular_steps[1][0] != 0:
        raise ValueError("Orthogonal local keys should not interfere")
    prediction, correction, readout = measurements[1]
    layout = case["published_layout"]
    elements = layout["rows"] * layout["value_dimensions"]
    return {
        "second-prediction": decimal(prediction),
        "second-correction": decimal(correction),
        "second-readout": decimal(readout),
        "bf16-kib": decimal(Fraction(elements * layout["bf16_bytes"], 1024)),
        "fp32-kib": decimal(Fraction(elements * layout["fp32_bytes"], 1024)),
        **{name: case["reported"][name] for name in ("gqa-4k", "gqa-64k", "own-4k", "own-64k")},
    }


def run_serial_program(start, program, required_order, schedule, modulus):
    value, trajectory = start, [start]
    for operation in schedule:
        step = len(trajectory) - 1
        if step == len(required_order):
            break
        if operation != required_order[step]:
            continue
        if operation == "lookup":
            value = program["lookup"][str(value)]
        else:
            value = (value + program["add"]) % modulus
        trajectory.append(value)
    return trajectory


def reversal_readouts(case):
    example = case["published_example"]
    lookup_first = ["lookup", "add"]
    arithmetic_first = ["add", "lookup"]

    def run(program, order, schedule):
        return run_serial_program(example["start"], example[program], order, schedule, example["modulus"])

    lookup_path = run("lookup_first", lookup_first, lookup_first)
    arithmetic_path = run("arithmetic_first", arithmetic_first, arithmetic_first)
    if lookup_path != arithmetic_path:
        raise ValueError("The author example must preserve the numerical trajectory")
    for passes in case["toy_core_passes"]:
        core = ["lookup"] * passes
        if run("lookup_first", lookup_first, core + ["add"]) != lookup_path:
            raise ValueError("Lookup then Coda should complete the first chain")
        if run("arithmetic_first", arithmetic_first, core + ["add"]) != arithmetic_path[:-1]:
            raise ValueError("The final Coda should arrive too late to supply the lookup")
        if run("arithmetic_first", arithmetic_first, core[:-1] + ["add", "lookup"]) != arithmetic_path:
            raise ValueError("Moving arithmetic before the last lookup should complete the second chain")

    def path(values):
        return " → ".join(map(str, values))

    reported = case["reported"]
    return {
        "lookup-first": path(lookup_path),
        "arithmetic-first": path(arithmetic_path),
        "chance": decimal(Fraction(100, reported["arithmetic_first_choices"])) + "%",
        **reported["percent_correct"],
    }


def qwen_readouts(case):
    width = case["config_excerpt"]["ple_embed_dim"]
    bytes_per_value = case["bytes_per_bf16"]
    return {
        "lookup-bytes": str(width * bytes_per_value),
        "table-gb": decimal(Fraction(case["table_parameters_estimate"] * bytes_per_value, 10**9)),
    }


def molmo_readouts(case):
    toy = case["toy"]
    scores = [list(map(Fraction, toy[scale])) for scale in ("patch_scores", "subpatch_scores", "location_scores")]
    logits = [sum(levels) for levels in zip(*scores, strict=True)]
    mask = [int(1 / (1 + exp(-logit)) >= Fraction(toy["threshold"])) for logit in logits]
    return {
        "mask-logits": ", ".join(map(decimal, logits)),
        "mask-bits": ", ".join(map(str, mask)),
    }


class Readouts(HTMLParser):
    def __init__(self):
        super().__init__()
        self.values = {}
        self.current = None

    def handle_starttag(self, tag, attrs):
        if tag == "code":
            self.current = dict(attrs).get("data-structure-readout")
            if self.current:
                if self.current in self.values:
                    raise ValueError(f"Duplicate readout: {self.current}")
                self.values[self.current] = ""

    def handle_data(self, data):
        if self.current:
            self.values[self.current] += data

    def handle_endtag(self, tag):
        if tag == "code":
            self.current = None


def verify_pages(folder, results):
    for prefix, page in PAGES.items():
        parser = Readouts()
        parser.feed((folder / page).read_text(encoding="utf-8"))
        expected = {key: value for key, value in results.items() if key.startswith(prefix + "-")}
        if parser.values != expected:
            raise ValueError(f"{folder / page}: expected {expected}, got {parser.values}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dist", type=Path, help="also verify the built Chinese and English pages")
    args = parser.parse_args()
    inputs = json.loads(Path(__file__).with_name("inputs.json").read_text(encoding="utf-8"))
    calculations = {
        "mflash": mflash_readouts,
        "nsd": nsd_readouts,
        "reversal": reversal_readouts,
        "qwen": qwen_readouts,
        "molmo": molmo_readouts,
    }
    results = {f"{prefix}-{name}": value for prefix, calculate in calculations.items()
               for name, value in calculate(inputs[prefix]).items()}
    if results != inputs["expected"]:
        raise ValueError(f"Expected {inputs['expected']}, got {results}")
    if args.dist:
        verify_pages(args.dist, results)
        verify_pages(args.dist / "en", results)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
