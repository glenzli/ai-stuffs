"""Recompute grouped KV quantization, attention outputs and packed cache size."""

from fractions import Fraction
import math
from pathlib import Path
import re


PAGE = Path(__file__).resolve().parents[3] / "src/content/efficient-inference.html"
KEYS = tuple((0, 15, i, 0) for i in range(4))
VALUES = tuple((x, 0, 0, 0) for x in (15, 1, 3, 0))
QUERY = (0, 0, 2, 0)


def quantize_group(values):
    first, last = min(values), max(values)
    if first == last:
        return values
    step = Fraction(last - first, 3)
    return tuple(first + step * round((x - first) / step) for x in values)


def quantize_tokens(matrix):
    return tuple(quantize_group(row) for row in matrix)


def quantize_channels(matrix):
    columns = tuple(quantize_group(col) for col in zip(*matrix, strict=True))
    return tuple(zip(*columns, strict=True))


def dot(left, right):
    return math.fsum(x * y for x, y in zip(left, right, strict=True))


def softmax(logits):
    masses = [math.exp(x - max(logits)) for x in logits]
    total = math.fsum(masses)
    return tuple(mass / total for mass in masses)


def attention(keys, values):
    logits = tuple(dot(QUERY, key) / math.sqrt(len(QUERY)) for key in keys)
    probabilities = softmax(logits)
    output = tuple(dot(probabilities, column) for column in zip(*values, strict=True))
    return logits, probabilities, output


def is_close(a, b):
    return math.isclose(a, b, abs_tol=1e-12, rel_tol=0)


def check_rows(source):
    baseline_logits, baseline_prob, baseline_output = attention(KEYS, VALUES)
    cases = {
        "full": (KEYS, VALUES),
        "token-token": (quantize_tokens(KEYS), quantize_tokens(VALUES)),
        "channel-token": (quantize_channels(KEYS), quantize_tokens(VALUES)),
        "channel-channel": (quantize_channels(KEYS), quantize_channels(VALUES)),
    }
    rendered = re.findall(r'<tr data-kv-axes="([^"]+)"><th scope="row">[^<]+</th>'
                          r'<td>([^<]+)</td><td>([^<]+)</td><td>([^<]+)</td></tr>', source)
    assert [case for case, *_ in rendered] == list(cases)
    diameter = max(math.dist(a, b) for a in VALUES for b in VALUES)
    for case, shown_logits, shown_weight, shown_output in rendered:
        keys, values = cases[case]
        logits, prob, output = attention(keys, values)
        assert shown_logits == ", ".join(f"{logit:g}" for logit in logits), case
        assert shown_weight == f"{prob[-1]:.4f}" and shown_output == f"{output[0]:.4f}", case
        key_change = tuple(new - old for new, old in zip(prob, baseline_prob, strict=True))
        key_effect = tuple(dot(key_change, col) for col in zip(*VALUES, strict=True))
        value_effect = tuple(
            dot(prob, tuple(new - old for new, old in zip(new_col, old_col, strict=True)))
            for new_col, old_col in zip(zip(*values, strict=True), zip(*VALUES, strict=True), strict=True)
        )
        for new, old, key, value in zip(output, baseline_output, key_effect, value_effect, strict=True):
            assert is_close(new - old, key + value), case
        logit_errors = tuple(new - old for new, old in zip(logits, baseline_logits, strict=True))
        bound = math.tanh((max(logit_errors) - min(logit_errors)) / 4)
        tv = math.fsum(map(abs, key_change)) / 2
        assert tv <= bound + 1e-12
        max_value_error = max(math.dist(a, b) for a, b in zip(VALUES, values, strict=True))
        assert math.dist(output, baseline_output) <= diameter * bound + max_value_error + 1e-12
        print(f"{case}: last weight {shown_weight}; first output {shown_output}")

    assert quantize_channels(KEYS) == KEYS
    assert quantize_tokens(VALUES) == VALUES
    assert softmax(tuple(x + 10 for x in baseline_logits)) == baseline_prob
    odds = math.exp(2)
    two_point_tv = softmax((0, 2))[1] - softmax((0, -2))[1]
    assert is_close(two_point_tv, math.tanh(1)) and is_close(two_point_tv, (odds - 1) / (odds + 1))


def check_bytes(source):
    tokens, heads, channels, residual = 4096, 8, 128, 128
    bits, group, metadata = 2, 32, 4
    assert (tokens - residual) % group == channels % group == 0
    elements_per_token = 2 * heads * channels
    packed_elements = (tokens - residual) * elements_per_token
    packed_bytes = Fraction(packed_elements * bits, 8)
    group_bytes = packed_elements // group * metadata
    residual_bytes = residual * elements_per_token * 2
    expected_bytes = packed_bytes + group_bytes + residual_bytes
    formula_bytes = elements_per_token * (
        2 * residual + (tokens - residual) * (Fraction(bits, 8) + Fraction(metadata, group))
    )
    full_bytes = tokens * elements_per_token * 2
    assert expected_bytes == formula_bytes == 3571712
    mib = 1024**2
    expected_strings = {
        "fp16": f"{float(Fraction(full_bytes, mib)):g} MiB",
        "quantized": f"{float(expected_bytes / mib):.5f} MiB",
        "ratio": f"{float(full_bytes / expected_bytes):.2f} 倍",
    }
    assert dict(re.findall(r'data-kv-bytes="([^"]+)">([^<]+)</strong>', source)) == expected_strings
    print("Cache:", full_bytes, "bytes →", expected_bytes, "bytes")


def main():
    source = PAGE.read_text(encoding="utf-8")
    check_rows(source)
    check_bytes(source)
    paper = dict(re.findall(r'data-kivipaper="([^"]+)">([^<]+)</span>', source))
    assert paper == {
        "value-token": "4.57", "value-channel": "3.73",
        "output-token": "3.55", "output-channel": "49.89",
    }
    assert float(paper["value-token"]) > float(paper["value-channel"])
    assert float(paper["output-token"]) < float(paper["output-channel"])
    print("KIVI v2 Table 2: transcribed entries match; rankings reverse.")


if __name__ == "__main__":
    main()
