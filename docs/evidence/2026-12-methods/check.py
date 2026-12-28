"""Recalculate five worked examples without model weights or network access."""
import argparse
from decimal import Decimal, ROUND_HALF_UP
from fractions import Fraction
from html.parser import HTMLParser
import json
from math import exp, log
from pathlib import Path
from statistics import mean


PAGES = {
    "trip": "scaling-laws.html",
    "flung": "generation-mechanisms.html",
    "olmo": "architecture-variants.html",
    "lod": "attention-kernels.html",
    "ror": "model-evaluation.html",
}


def decimal(value, places=None):
    result = Decimal(value.numerator) / Decimal(value.denominator)
    if places is None:
        return format(result.normalize(), "f").replace("-", "−")
    quantum = Decimal(1).scaleb(-places)
    return format(result.quantize(quantum, rounding=ROUND_HALF_UP), "f")


def recalculate(data):
    trip = data["trip"]
    rewards = list(map(Fraction, trip["example_rewards"]))
    advantages = [reward - mean(rewards[:i] + rewards[i + 1:]) for i, reward in enumerate(rewards)]
    multiplier = Fraction(trip["equivalent_unique_tokens"], trip["unique_tokens"])

    flung = data["flung"]
    embeddings = map(Fraction, flung["embeddings"])
    probabilities = map(Fraction, flung["probabilities"])
    clean = sum(embedding * probability for embedding, probability in zip(embeddings, probabilities))
    noisy = Fraction(flung["noisy_state"])
    velocity = (noisy - clean) / Fraction(flung["time"])
    euler = noisy + Fraction(flung["time_step"]) * velocity

    olmo = data["olmo"]
    prefix = olmo["example_prefix_scores"]

    def choose_pool(scores):
        means = list(map(mean, zip(*scores)))
        return olmo["pools"][means.index(max(means))]

    lod = data["lod"]
    values = lod["region_values"]
    exact_weight = lod["exact_weight"]
    exact_numerator = exact_weight * lod["exact_value"]

    def attention(weights):
        region_numerator = sum(weight * value for weight, value in zip(weights, values))
        dense = (exact_numerator + region_numerator) / (exact_weight + sum(weights))
        summary_weight = len(weights) * exp(mean([log(weight) for weight in weights]))
        summary = (exact_numerator + summary_weight * mean(values)) / (exact_weight + summary_weight)
        return dense, summary

    equal_dense, equal_summary = attention(lod["equal_weights"])
    mixed_dense, mixed_summary = attention(lod["mixed_weights"])
    full = Fraction(lod["qwen_128k_full_bf16_gib"])
    quantized = Fraction(lod["qwen_128k_three_tier_int4_gib"])

    ror = data["ror"]

    def reader_score(values):
        probabilities = list(map(Fraction, values))
        return 2 * probabilities[ror["true_option_index"]] - sum(probability**2 for probability in probabilities)

    return {
        "trip-advantages": ", ".join(map(decimal, advantages)),
        "trip-multiplier": decimal(multiplier, 2) + "×",
        "flung-clean": decimal(clean),
        "flung-velocity": decimal(velocity),
        "flung-euler": decimal(euler),
        "olmo-prefix-pool": choose_pool(prefix),
        "olmo-document-pool": choose_pool(prefix + olmo["example_suffix_scores"]),
        "lod-equal-dense": f"{equal_dense:.3f}",
        "lod-equal-summary": f"{equal_summary:.3f}",
        "lod-pruned": f"{lod['exact_value']:.3f}",
        "lod-mixed-dense": f"{mixed_dense:.3f}",
        "lod-mixed-summary": f"{mixed_summary:.3f}",
        "lod-cache-reduction": decimal(100 * (full - quantized) / full, 1) + "%",
        "ror-before": decimal(reader_score(ror["before"]), 3),
        "ror-after": decimal(reader_score(ror["after"]), 3),
    }


class MethodReadouts(HTMLParser):
    def __init__(self):
        super().__init__()
        self.values = {}
        self.current = None

    def handle_starttag(self, tag, attrs):
        if tag == "code":
            self.current = dict(attrs).get("data-method-readout")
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
        parser = MethodReadouts()
        parser.feed((folder / page).read_text(encoding="utf-8"))
        expected = {key: value for key, value in results.items() if key.startswith(prefix + "-")}
        actual = {key: value.strip() for key, value in parser.values.items()}
        if actual != expected:
            raise ValueError(f"{folder / page}: expected {expected}, got {actual}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dist", type=Path, help="also verify the built Chinese and English pages")
    args = parser.parse_args()
    inputs = json.loads(Path(__file__).with_name("inputs.json").read_text(encoding="utf-8"))
    results = recalculate(inputs)
    if results != inputs["expected"]:
        raise ValueError(f"Expected {inputs['expected']}, got {results}")
    if args.dist:
        verify_pages(args.dist, results)
        verify_pages(args.dist / "en", results)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
