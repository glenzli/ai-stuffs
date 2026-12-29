"""Check fixed scheduling examples and a saved path from text to model output."""
import argparse
import codecs
from decimal import Decimal
from fractions import Fraction
import hashlib
from html.parser import HTMLParser
from itertools import takewhile
import json
from math import exp, expm1, fsum, log, log1p, log2
from pathlib import Path
from typing import NamedTuple


PAGES = (
    "training-systems-deep.html",
    "rl-posttraining.html",
    "agents-context.html",
    "generation-mechanisms.html",
    "index.html",
    "data-tokenizer.html",
    "decoding-algorithms.html",
    "training.html",
    "model-evaluation.html",
)


def decimal(value):
    value = Fraction(value)
    return format((Decimal(value.numerator) / Decimal(value.denominator)).normalize(), "f")


def panpipe(case):
    readouts = {}
    for name, stages in case["toy"]["stage_chunk_pass_ticks"].items():
        stage_bounds = []
        for stage in stages:
            # Enumerate every pair of chunks that could share a slot at this stage.
            stage_bounds.append(max(forward + backward for forward, _ in stage for _, backward in stage))
        readouts[f"pan-{name}-slot"] = str(max(stage_bounds))

    counts = case["toy"]["valid_tokens"]
    means = case["toy"]["chunk_means"]
    return readouts | {
        "pan-token-mean": decimal(Fraction(sum(n * loss for n, loss in zip(counts, means, strict=True)), sum(counts))),
        "pan-chunk-mean": decimal(Fraction(sum(means), len(means))),
        **{f"pan-{name}": value for name, value in case["reported"]["tokens_per_second_per_gpu"].items()},
    }


def async_rl(case):
    toy = case["toy"]
    rate = toy["groups_per_step"]
    generation_time = toy["generation_steps"]
    readouts = {}
    for name, queue_time in toy["queue_steps"].items():
        warmup = generation_time + queue_time
        end = warmup + toy["sampled_steady_steps"]
        groups = [(start, start + generation_time, start + warmup)
                  for start in range(end) for _ in range(rate)]
        measured_lag = []
        estimated_lag = []
        for step in range(warmup, end):
            in_flight = sum(start <= step < ready for start, ready, _ in groups)
            queued = sum(ready <= step < consume for _, ready, consume in groups)
            dequeued = [step - start for start, _, consume in groups if consume == step]
            if [in_flight, queued] != toy["steady_occupancy"][name] or len(dequeued) != rate:
                raise ValueError("The event trace did not reach the expected steady state")
            measured_lag.extend(dequeued)
            estimated_lag.append(Fraction(in_flight + queued, len(dequeued)))
        observed = Fraction(sum(measured_lag), len(measured_lag))
        if any(estimate != observed for estimate in estimated_lag):
            raise ValueError("Event-log weight gaps disagree with the steady-state queue relation")
        readouts[f"queue-{name}-lag"] = decimal(observed)

    for train, rollout in toy["train_rollout_splits"]:
        step_time = max(Fraction(toy["train_work_node_seconds"], train),
                        Fraction(toy["rollout_work_node_seconds"], rollout))
        readouts[f"queue-split-{train}-{rollout}"] = decimal(step_time)
    return readouts | {f"queue-reported-{name}": value for name, value in case["reported"]["readouts"].items()}


def context_bookmark(case):
    toy = case["toy"]
    active_observation = toy["old_observation"]
    archive = {toy["bookmark"]: active_observation}
    active_observation = toy["bookmark"]
    recovered = archive[active_observation]
    current = toy["current_observation"]
    if recovered != toy["old_observation"] or recovered == current:
        raise ValueError("The bookmark should recover the old observation verbatim")
    return {
        "bookmark-current": str(json.loads(current)["in_stock"]),
        "bookmark-recovered": str(json.loads(recovered)["in_stock"]),
        "bookmark-summary-score": case["reported"]["summary-score"],
        "bookmark-cb-score": case["reported"]["cb-score"],
    }


def basil_depth(case):
    def depth(repeats):
        return case["prelude_blocks"] + repeats * case["shared_core_blocks"] + case["coda_blocks"]

    inference_depth = depth(case["inference_core_repeats"])
    training_depths = list(map(depth, case["training_core_repeats"]))
    return {
        "basil-inference-depth": str(inference_depth),
        "basil-mean-depth": decimal(Fraction(sum(training_depths), len(training_depths))),
        "basil-three-passes": str(inference_depth * case["example_denoising_passes"]),
    }


def byte_pieces(case):
    offset = case["byte_id_offset"]
    pieces = {offset + byte: bytes([byte]) for byte in range(256)}
    for left, right, merged in case["ordered_merges"]:
        if merged in pieces:
            raise ValueError(f"Merge redefines a piece: {merged}")
        pieces[merged] = pieces[left] + pieces[right]
    return pieces


def encode(text, case):
    ids = [byte + case["byte_id_offset"] for byte in text.encode("utf-8")]
    used_merges = []
    for left, right, merged in case["ordered_merges"]:
        output = []
        position = 0
        while position < len(ids):
            if ids[position:position + 2] == [left, right]:
                output.append(merged)
                position += 2
            else:
                output.append(ids[position])
                position += 1
        if len(ids) != len(output):
            used_merges.append((left, right, merged))
        ids = output
    return ids, used_merges


def token_trace(case):
    pieces = byte_pieces(case)
    utf8 = case["request"].encode("utf-8")
    ids, applied = encode(case["request"], case)
    spaced_ids, _ = encode(case["with_space"], case)
    if b"".join(pieces[id_] for id_ in ids) != utf8:
        raise ValueError("The token bytes must recover the original prompt")
    if b"".join(pieces[id_] for id_ in spaced_ids).decode("utf-8") != case["with_space"]:
        raise ValueError("The token bytes must preserve the space in the prompt")
    left, right, merged = next(rule for rule in applied if rule[2] == case["cross_character_merge"])
    try:
        pieces[merged].decode("utf-8")
    except UnicodeDecodeError:
        pass
    else:
        raise ValueError("The selected merge should end inside a UTF-8 character")

    logits = case["first_logits"]
    if len(logits) != case["config"]["vocab_size"]:
        raise ValueError("Expected one saved logit per vocabulary entry")
    top = max(range(len(logits)), key=logits.__getitem__)
    if top != case["first_generated_ids"][0]:
        raise ValueError("The saved first token should be the greedy choice")
    probability = 1 / fsum(exp(logit - logits[top]) for logit in logits)
    decoder = codecs.getincrementaldecoder("utf-8")()
    emitted = [decoder.decode(pieces[id_], final=False) for id_ in case["first_generated_ids"]]
    if emitted != case["stream_fragments"] or decoder.decode(b"", final=True):
        raise ValueError("The saved bytes do not emit the expected text fragments")

    return {
        "token-byte-count": str(len(utf8)),
        "token-content-ids": ", ".join(map(str, ids)),
        "token-prompt-ids": ", ".join(map(str, [case["tokenizer_special"]["bos"], *ids])),
        "token-greedy-id": str(top),
        "token-greedy-prob": f"{probability:.2%}",
        "token-first-bytes": pieces[top].hex(" ").upper(),
        "token-second-bytes": pieces[case["first_generated_ids"][1]].hex(" ").upper(),
        "token-utf8": utf8.hex(" ").upper(),
        "token-cross-merge": f"{left}, {right} → {merged}",
        "token-spaced-ids": ", ".join(map(str, spaced_ids)),
    }


def token_prefix_reuse(case):
    prompts = [*case["prefix_prompts"], case["request"]]
    bos = case["tokenizer_special"]["bos"]
    single, pair, full = ([bos, *encode(prompt, case)[0]] for prompt in prompts)

    def matched_prefix(left, right):
        return [old for old, _ in takewhile(lambda pair: pair[0] == pair[1], zip(left, right))]

    return {
        "prefix-single": str(single),
        "prefix-pair": str(pair),
        "prefix-full": str(full),
        "prefix-single-to-pair": str(matched_prefix(single, pair)),
        "prefix-pair-to-full": str(matched_prefix(pair, full)),
    }


class StopStep(NamedTuple):
    token: int
    payload: bytes
    incomplete_bytes: bytes
    decoded: str
    pending: str
    sent: str
    matched: bool


def stop_trace(pieces, ids, marker):
    """Replay a stream that strips its stop string and leaves sent text in place."""
    decoder = codecs.getincrementaldecoder("utf-8")()
    pending = ""
    for token in ids:
        payload = pieces[token]
        decoded = decoder.decode(payload, final=False)
        incomplete_bytes, _ = decoder.getstate()
        candidate = pending + decoded
        before, match, _ = candidate.partition(marker)
        if match:
            yield StopStep(token, payload, incomplete_bytes, decoded, "", before, True)
            return

        longest = min(len(marker) - 1, len(candidate))
        overlap = next((size for size in range(longest, 0, -1) if candidate.endswith(marker[:size])), 0)
        boundary = len(candidate) - overlap
        pending = candidate[boundary:]
        yield StopStep(token, payload, incomplete_bytes, decoded, pending, candidate[:boundary], False)


def streaming_stop(case, policy):
    pieces = byte_pieces(case)
    ids = case["first_generated_ids"]
    readouts = {}
    steps = stop_trace(pieces, ids, policy["marker"])
    for index, step in enumerate(steps, 1):
        readouts[f"stop-token-{index}"] = f"{step.token} · {step.payload.hex(' ').upper()}"
        readouts[f"stop-decoded-{index}"] = json.dumps(step.decoded, ensure_ascii=False)
        readouts[f"stop-pending-{index}"] = json.dumps(step.pending, ensure_ascii=False)
        readouts[f"stop-sent-{index}"] = json.dumps(step.sent, ensure_ascii=False)
        if step.matched:
            readouts["stop-hit-token"] = str(step.token)

    alternative = stop_trace(pieces, ids, policy["alternative_marker"])
    first_send = next(step for step in alternative if step.sent)
    readouts["stop-alt-send-token"] = str(first_send.token)
    readouts["stop-alt-send"] = json.dumps(first_send.sent, ensure_ascii=False)

    for limit in policy["length_limits"]:
        capped = list(stop_trace(pieces, ids[:limit], policy["marker"]))
        if not capped or len(capped) != limit or capped[-1].matched:
            raise ValueError("The capped examples must reach their length limit before matching the stop string")
        last = capped[-1]
        # At the length cap, send held text and leave incomplete UTF-8 bytes out of the stream.
        visible = "".join(step.sent for step in capped) + last.pending
        readouts[f"stream-limit-{limit}"] = str(limit)
        readouts[f"stream-limit-{limit}-ids"] = ", ".join(str(step.token) for step in capped)
        readouts[f"stream-limit-{limit}-bytes"] = last.incomplete_bytes.hex(" ").upper() or "—"
        readouts[f"stream-limit-{limit}-pending"] = json.dumps(last.pending, ensure_ascii=False)
        readouts[f"stream-limit-{limit}-visible"] = json.dumps(visible, ensure_ascii=False)
    return readouts


def shifted_packet(case):
    symbols = case["symbols"]
    prefix = [symbols["BOS"], *(symbols[name] for name in case["problem"]), symbols["SEP"]]
    answer = [symbols[name] for name in reversed(case["problem"])] + [symbols["EOS"]]
    sequence = prefix + answer
    labels = sequence[1:]
    labels[:len(prefix) - 1] = [case["ignore_index"]] * (len(prefix) - 1)
    return {
        "embedding-shape-demo": f'{len(symbols)} × {case["embedding_illustration_width"]}',
        "shift-packet": {
            "input_ids": sequence[:-1],
            "attention_mask": [1] * len(labels),
            "labels": labels,
        },
    }


def correct_logit_probe(case):
    probability = Fraction(case["correct_probability"])
    step = Fraction(case["score_step"])
    # Raising just the correct score rescales its share of the original softmax denominator.
    loss_drop = float(step) - log1p(float(probability) * expm1(float(step)))
    return {
        "gradient-logit-step": decimal(step),
        "gradient-checked-drop": f"{loss_drop:.4f}",
    }


def vocabulary_growth(case):
    old_logits = case["old_logits"]
    new_logits = [*old_logits, case["new_logit"]]
    readouts = {}
    for label, logits in (("old", old_logits), ("new", new_logits)):
        peak = max(logits)
        normalizer = fsum(exp(score - peak) for score in logits)
        target = logits[case["target_index"]] - peak
        probability = exp(target) / normalizer
        loss = log(normalizer) - target
        readouts[f"vocab-{label}-logits"] = json.dumps(logits)
        readouts[f"vocab-{label}-prob"] = f"{probability:.4f}"
        readouts[f"vocab-{label}-loss"] = f"{loss:.4f}"
    return readouts


def vocabulary_initialization(case):
    scores = case["first_logits"]
    count = len(scores)
    peak = max(scores)
    old_weight = fsum(exp(score - peak) for score in scores)
    mean = fsum(scores) / count
    readouts = {
        "init-vocab-size": str(count),
        "init-mean-bound": f"{1 / (count + 1):.5%}",
    }
    for label, score in (("zero", 0), ("mean", mean), ("copy", peak)):
        weight = exp(score - peak)
        readouts[f"init-{label}-score"] = f"{score:.5f}"
        readouts[f"init-{label}-mass"] = f"{weight / (old_weight + weight):.5%}"
    return readouts


def byte_normalized_loss(case, exercise):
    byte_count = len(case["request"].encode("utf-8"))
    archived_ids, _ = encode(case["request"], case)
    readouts = {"byte-loss-bytes": str(byte_count)}
    for label, token_count in (("archive", len(archived_ids)), ("bytes", byte_count)):
        probability = Fraction(exercise[label])
        bits_per_token = -log2(probability)
        bits = bits_per_token * token_count
        readouts[f"byte-loss-{label}-tokens"] = str(token_count)
        readouts[f"byte-loss-{label}-bits-token"] = f"{bits_per_token:g}"
        readouts[f"byte-loss-{label}-bits"] = f"{bits:g}"
        readouts[f"byte-loss-{label}-bpb"] = f"{bits / byte_count:g}"
    return readouts


class MarkedReadouts(HTMLParser):
    def __init__(self):
        super().__init__()
        self.current = None
        self.values = {}

    def handle_starttag(self, tag, attrs):
        if tag == "code":
            self.current = dict(attrs).get("data-runtime-readout")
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


def verify_pages(folder, expected):
    parser = MarkedReadouts()
    for page in PAGES:
        parser.feed((folder / page).read_text(encoding="utf-8"))
    actual = {name: (json.loads(value) if name == "shift-packet" else value.strip())
              for name, value in parser.values.items()}
    if actual != expected:
        difference = sorted(name for name in expected.keys() | actual.keys() if expected.get(name) != actual.get(name))
        raise ValueError(f"{folder}: example readouts differ at {', '.join(difference)}")


def verify_archive(root, case, prompt_ids):
    def verified(path_key, sha_key):
        path = root / case["archive"][path_key]
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != case["archive"][sha_key]:
            raise ValueError(f"Archive snapshot differs: {path}")
        return json.loads(data)

    tokenizer = verified("tokenizer", "tokenizer_sha256")
    report = verified("replay_report", "replay_report_sha256")
    reference = report["cases"]["reference"]
    saved_merges = [rule["pair"] + [rule["id"]] for rule in tokenizer["merges"]]
    if tokenizer["schema"] != case["tokenizer_schema"] or tokenizer["special"] != case["tokenizer_special"]:
        raise ValueError("The tokenizer schema or control IDs differ from the archive")
    if saved_merges != case["ordered_merges"]:
        raise ValueError("The BPE rules differ from the archive")
    if any(tokenizer["vocabulary_hex"][str(id_)] != payload.hex() for id_, payload in byte_pieces(case).items()):
        raise ValueError("The byte pieces disagree with the archive")
    model = {field: case[field] for field in ("config", "seed", "update")}
    if model != report["model"] or report["request"] != case["request"]:
        raise ValueError("The checkpoint or input text differs from the saved replay")
    if reference["input_ids"] != [int(value) for value in prompt_ids.split(", ")]:
        raise ValueError("The input IDs disagree with the saved replay")
    generated = reference["generation"]["tokens"][:len(case["first_generated_ids"])]
    if reference["first_logits"] != case["first_logits"] or generated != case["first_generated_ids"]:
        raise ValueError("The logits or generated IDs differ from the saved replay")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dist", type=Path, help="check both editions against the calculated readouts")
    parser.add_argument("--repo", type=Path, help="verify the tokenizer and generation snapshots against their archives")
    args = parser.parse_args()
    inputs = json.loads(Path(__file__).with_name("inputs.json").read_text(encoding="utf-8"))
    results = (
        panpipe(inputs["pan"]) | async_rl(inputs["queue"]) | context_bookmark(inputs["bookmark"])
        | basil_depth(inputs["basil"]) | token_trace(inputs["token"]) | shifted_packet(inputs["shift"])
        | token_prefix_reuse(inputs["token"]) | correct_logit_probe(inputs["gradient_probe"])
        | streaming_stop(inputs["token"], inputs["stream_stop"]) | vocabulary_growth(inputs["vocab_growth"])
        | vocabulary_initialization(inputs["token"]) | byte_normalized_loss(inputs["token"], inputs["byte_loss_demo"])
    )
    if results != inputs["expected"]:
        raise ValueError(f"Expected {inputs['expected']}, got {results}")
    if args.repo:
        verify_archive(args.repo, inputs["token"], results["token-prompt-ids"])
    if args.dist:
        verify_pages(args.dist, results)
        verify_pages(args.dist / "en", results)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
