"""Replay a finite shuffled data stream from its last committed training update."""

import argparse
from collections import Counter
from fractions import Fraction
import hashlib
from itertools import chain, islice, zip_longest
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs/evidence/streaming-resume"
PAGE = ROOT / "src/content/data-tokenizer.html"
CASES = ("full", "no-buffer", "reset-draw", "no-prefetch")


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def source_rows(shards):
    rows = [(f"{shard['id']}{index}", y) for shard in shards for index, y in enumerate(shard["targets"])]
    assert len(dict(rows)) == len(rows)
    return rows


class BufferedShuffle:
    def __init__(self, rows, size, seed, state=None):
        self.rows, self.size, self.seed = rows, size, seed
        self.next_raw = state["next_raw"] if state else 0
        self.draw = state["draw"] if state else 0
        self.buffer = list(state["buffer"]) if state else []
        assert size > 0 and 0 <= self.next_raw <= len(rows) and self.draw >= 0
        assert len(set(self.buffer)) == len(self.buffer) <= size
        assert all(0 <= index < self.next_raw for index in self.buffer)
        self.fill()

    def fill(self):
        while len(self.buffer) < self.size and self.next_raw < len(self.rows):
            self.buffer.append(self.next_raw)
            self.next_raw += 1

    def __iter__(self):
        while self.buffer:
            digest = hashlib.sha256(f"{self.seed}:{self.draw}".encode()).digest()
            slot = int.from_bytes(digest[:8], "big") % len(self.buffer)
            row = self.buffer[slot]
            if self.next_raw < len(self.rows):
                self.buffer[slot] = self.next_raw
                self.next_raw += 1
            else:
                self.buffer.pop(slot)
            self.draw += 1
            yield self.rows[row][0]

    def state(self):
        return {"next_raw": self.next_raw, "draw": self.draw, "buffer": list(self.buffer)}


def batches(stream, width):
    iterator = iter(stream)
    while batch := list(islice(iterator, width)):
        yield batch


def train(groups, values, rate, initial=Fraction()):
    parameter = initial
    trace = []
    for group in groups:
        mean = Fraction(sum(values[name] for name in group), len(group))
        parameter -= rate * (parameter - mean)
        trace.append(parameter)
    return trace


def source_identity(rows):
    return hashlib.sha256(encode(rows).encode()).hexdigest()


def snapshot(spec, rows, completed, prefetched):
    stream = BufferedShuffle(rows, spec["shuffle_buffer"], spec["seed"])
    deliver = batches(stream, spec["batch_size"])
    prefix = train(islice(deliver, completed), dict(rows), Fraction(spec["learning_rate"]))
    queue = list(islice(deliver, prefetched))
    state = {"source": source_identity(rows), "reader": stream.state(), "queue": queue,
             "updates": completed, "parameter": str(prefix[-1] if prefix else Fraction())}
    return encode(state)


def restore(spec, rows, archive, case):
    saved = json.loads(archive)
    if saved["source"] != source_identity(rows):
        raise ValueError("the ordered source manifest has changed")
    reader, queue = saved["reader"], saved["queue"]
    if case == "no-buffer":
        reader["buffer"] = []
    elif case == "reset-draw":
        reader["draw"] = 0
    elif case == "no-prefetch":
        queue = []
    stream = BufferedShuffle(rows, spec["shuffle_buffer"], spec["seed"], reader)
    return list(chain(queue, batches(stream, spec["batch_size"]))), Fraction(saved["parameter"])


def compare(reference, observed, initial, values, rate):
    expected_ids, observed_ids = map(lambda rows: Counter(chain.from_iterable(rows)), (reference, observed))
    reference_trace = train(reference, values, rate, initial)
    observed_trace = train(observed, values, rate, initial)
    final = observed_trace[-1] if observed_trace else initial
    first = next((i for i, (a, b) in enumerate(zip_longest(reference, observed), 1) if a != b), None)
    return {"batches": observed, "first_changed_batch": first,
            "missing_ids": sorted((expected_ids - observed_ids).elements()),
            "extra_ids": sorted((observed_ids - expected_ids).elements()),
            "parameter_trace": [str(x) for x in observed_trace],
            "final_absolute_error": str(abs(final - reference_trace[-1]))}


def run(spec):
    rows = source_rows(spec["shards"])
    rate = Fraction(spec["learning_rate"])
    values = dict(rows)
    baseline = list(batches(BufferedShuffle(rows, spec["shuffle_buffer"], spec["seed"]), spec["batch_size"]))
    assert Counter(chain.from_iterable(baseline)) == Counter(values.keys())
    trajectory = [Fraction(), *train(baseline, values, rate)]
    verified_states = 0
    for completed in range(len(baseline) + 1):
        for prefetched in range(min(len(baseline) - completed, spec["prefetch_batches"]) + 1):
            archive = snapshot(spec, rows, completed, prefetched)
            sequence, parameter = restore(spec, rows, archive, "full")
            assert sequence == baseline[completed:] and parameter == trajectory[completed]
            assert train(sequence, values, rate, parameter) == trajectory[completed+1:]
            verified_states += 1

    cut = spec["checkpoint_after_updates"]
    archive = snapshot(spec, rows, cut, spec["prefetch_batches"])
    expected = baseline[cut:]
    controls = {}
    for case in CASES:
        observed, parameter = restore(spec, rows, archive, case)
        controls[case] = compare(expected, observed, parameter, values, rate)
    assert controls["full"]["first_changed_batch"] is None
    assert controls["full"]["final_absolute_error"] == "0"
    assert len(controls["no-buffer"]["missing_ids"]) == spec["shuffle_buffer"]
    assert not controls["reset-draw"]["missing_ids"] and not controls["reset-draw"]["extra_ids"]
    assert all(Fraction(controls[case]["final_absolute_error"]) > 0 for case in CASES[1:])
    assert controls["no-prefetch"]["missing_ids"] == sorted(chain.from_iterable(json.loads(archive)["queue"]))
    reordered = source_rows(spec["shards"][::-1])
    try:
        restore(spec, reordered, archive, "full")
    except ValueError as error:
        assert str(error) == "the ordered source manifest has changed"
    else:
        raise AssertionError("different source order was accepted")
    return {"input_sha256": hashlib.sha256((EVIDENCE / "inputs.json").read_bytes()).hexdigest(),
            "source_rows": len(rows), "checked_states": verified_states, "checkpoint": json.loads(archive),
            "reference_batches": baseline, "reference_parameters": [str(value) for value in trajectory],
            "cases": controls}


def verify_page(result):
    source = PAGE.read_text()
    table = re.findall(r'<tr data-stream-case="([a-z-]+)">(.*?)</tr>', source, re.S)
    assert [case for case, _ in table] == list(CASES)
    for name, html in table:
        row = result["cases"][name]
        expected = [str(row["first_changed_batch"] or "—"), str(len(row["missing_ids"])),
                    f'{float(Fraction(row["final_absolute_error"])):.6f}']
        assert re.findall(r"<td>([^<]+)</td>", html) == expected, (name, expected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    result = run(json.loads((EVIDENCE / "inputs.json").read_text()))
    report = EVIDENCE / "results.json"
    if args.record:
        with report.open("x") as out:
            json.dump(result, out, ensure_ascii=False, indent=2)
            out.write("\n")
    else:
        assert result == json.loads(report.read_text())
        verify_page(result)
    print(json.dumps({"checked_states": result["checked_states"], "checkpoint": result["checkpoint"],
                      "cases": {name: [row["first_changed_batch"], row["missing_ids"], row["final_absolute_error"]]
                                for name, row in result["cases"].items()}}, ensure_ascii=False))
