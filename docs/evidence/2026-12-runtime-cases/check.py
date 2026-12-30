"""Check fixed scheduling examples and a saved path from text to model output."""
import argparse
import codecs
from decimal import Decimal
from fractions import Fraction
import hashlib
from html.parser import HTMLParser
from itertools import takewhile
import json
from math import exp, expm1, fsum, log, log1p, log2, sqrt
from pathlib import Path
import sys
from typing import NamedTuple


PAGES = (
    "training-systems-deep.html",
    "rl-posttraining.html",
    "agents-context.html",
    "generation-mechanisms.html",
    "index.html",
    "inference-engine.html",
    "transformer-lab.html",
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


def text_sketch_readouts(case, pieces, ids, utf8):
    matrix = case["matrix_preview"]
    prompt = [case["tokenizer_special"]["bos"], *ids]
    if matrix["input_ids"] != prompt:
        raise ValueError("The matrix preview does not use the archived prompt IDs")
    rows, logits = matrix["embedding"], matrix["scores"]
    options = sorted(range(len(case["first_logits"])), key=lambda i: (-case["first_logits"][i], i))[:3]
    if matrix["score_ids"] != options or len(rows) != len(prompt) or len(logits) != len(prompt):
        raise ValueError("The matrix previews must cover all prompt positions and the top three final-row IDs")
    if any(len(row) != 3 for row in [*rows, *logits]):
        raise ValueError("The two previews each show three columns")
    if any(abs(value - case["first_logits"][id_]) > 1e-5 for value, id_ in zip(logits[-1], options)):
        raise ValueError("The selected final-row cells differ from the archived logits")
    readouts = {
        "text-sketch-utf8": utf8.hex(" ").upper(),
        "text-sketch-embedding-shape": f'{len(prompt)} × {case["config"]["width"]}',
        "text-sketch-scores-shape": f'{len(prompt)} × {case["config"]["vocab_size"]}',
        "text-sketch-score-ids": " ".join(map(str, options)),
    }
    for position, id_ in enumerate(ids):
        readouts[f"text-sketch-piece-{position}"] = str(id_)
        readouts[f"text-sketch-piece-bytes-{position}"] = pieces[id_].hex(" ").upper()
    for position, (row, scores) in enumerate(zip(rows, logits)):
        readouts[f"text-sketch-embedding-{position}"] = " ".join(f"{value:.4f}" for value in row)
        readouts[f"text-sketch-scores-{position}"] = " ".join(f"{value:.4f}" for value in scores)
    for round_, id_ in enumerate(case["first_generated_ids"][:2]):
        readouts[f"text-sketch-prefix-{round_}"] = " ".join(map(str, [*prompt, *case["first_generated_ids"][:round_]]))
        readouts[f"text-sketch-generated-{round_}"] = str(id_)
    return readouts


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
    emitted = []
    visible = ""
    stream_readouts = {}
    for step, id_ in enumerate(case["first_generated_ids"], 1):
        chunk = pieces[id_]
        staged = decoder.getstate()[0] + chunk
        fragment = decoder.decode(chunk, final=False)
        emitted.append(fragment)
        visible += fragment
        marker = f"byte-step-{step}"
        stream_readouts |= {
            f"{marker}-id": str(id_),
            f"{marker}-chunk": chunk.hex(" ").upper(),
            f"{marker}-staged": staged.hex(" ").upper(),
            f"{marker}-pending": decoder.getstate()[0].hex(" ").upper() or "—",
            f"{marker}-visible": visible or "—",
        }
    if emitted != case["stream_fragments"] or decoder.decode(b"", final=True):
        raise ValueError("The saved bytes do not emit the expected text fragments")

    return text_sketch_readouts(case, pieces, ids, utf8) | stream_readouts | {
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


def reversal_prefix(case):
    symbols = case["symbols"]
    return [symbols["BOS"], *(symbols[name] for name in case["problem"]), symbols["SEP"]]


def attention_readouts(lookup, prefix):
    trace = lookup["attention"]
    queries, scores, values = trace["queries"], trace["scores"], trace["value_first"]
    if queries != [1, len(prefix) - 1] or len(scores) != len(queries):
        raise ValueError("The attention replay needs the second and final input positions")
    if len(values) != len(prefix) or any(len(row) != len(prefix) for row in scores):
        raise ValueError("The attention rows must cover all input positions")
    readouts = {}
    for query, row in zip(queries, scores):
        visible = row[:query + 1]
        peak = max(visible)
        totals = [exp(score - peak) for score in visible]
        denom = fsum(totals)
        for position, score in enumerate(row):
            readouts[f"attention-{query}-score-{position}"] = f"{score:.4f}" if position <= query else "—"
            weight = totals[position] / denom if position <= query else 0
            readouts[f"attention-{query}-weight-{position}"] = f"{weight:.2%}"
    contributions = [value * weight / denom for value, weight in zip(values, totals)]
    for position, value in enumerate(values):
        readouts[f"attention-value-{position}"] = f"{value:.4f}"
        readouts[f"attention-term-{position}"] = f"{contributions[position]:.4f}"
    readouts["attention-first-output"] = f"{fsum(contributions):.4f}"
    return readouts


def reversal_readouts(case, prefix):
    lookup = case["lookup"]
    rows = lookup["embedding_rows"]
    columns = case["embedding_illustration_width"]
    width = lookup["config"]["width"]
    logits = lookup["first_logits"]
    if len(rows) != len(logits) or len(rows) != len(case["symbols"]) or any(len(row) != width for row in rows):
        raise ValueError("The saved lookup and score rows must match the model's vocabulary and width")
    position = lookup["position_row"]
    sep = rows[prefix[-1]][:columns]
    sep_positioned = [value + offset for value, offset in zip(sep, position)]
    blocks = lookup["block_rows"]
    if len(blocks) != lookup["config"]["depth"] or any(len(row) != columns for row in [position, *blocks]):
        raise ValueError("The position and block snapshots must cover the same displayed columns")

    def vector(row):
        return " ".join(f"{value:.4f}" for value in row[:columns])

    peak = max(logits)
    top = logits.index(peak)
    weights = [exp(score - peak) for score in logits]
    total = fsum(weights)
    target = case["symbols"][case["problem"][-1]]
    loss = log(total) + peak - logits[target]
    readouts = {
        "lookup-prefix": ", ".join(map(str, prefix)),
        "lookup-table-shape": f"{len(rows)} × {width}",
        "lookup-input-shape": f"{len(prefix)} × {width}",
        "lookup-sep-embedding": vector(sep),
        "lookup-sep-position": vector(position),
        "lookup-sep-start": vector(sep_positioned),
        "lookup-top-id": str(top),
        "lookup-first-loss": f"{loss:.4f}",
        "home-sep-input": vector(sep),
        "home-sep-positioned": vector(sep_positioned),
        "home-sep-context": vector(blocks[-1]),
        "home-guess-logit": f"{logits[top]:.4f}",
        "home-target-logit": f"{logits[target]:.4f}",
        "home-guess-token": next(symbol for symbol, id_ in case["symbols"].items() if id_ == top),
    }
    for id_, row in enumerate(rows):
        readouts[f"lookup-table-row-{id_}"] = vector(row)
        readouts[f"lookup-logit-{id_}"] = f"{logits[id_]:.4f}"
        readouts[f"lookup-probability-{id_}"] = f"{weights[id_] / total:.2%}"
    for index, id_ in enumerate(prefix):
        readouts[f"lookup-input-row-{index}"] = vector(rows[id_])
    for index, row in enumerate(blocks, 1):
        readouts[f"lookup-sep-block-{index}"] = vector(row)
    return readouts


def update_sketch_readouts(case, labels):
    update = case["update"]
    row, column = update["coordinate"]
    if [row, column] != [case["symbols"]["A"], 0]:
        raise ValueError("The update sketch follows the first coordinate of A")
    old = case["lookup"]["embedding_rows"][row][column]
    change = -update["learning_rate"] * update["gradient"]
    if abs(old + change - update["weight_after"]) > 1e-7:
        raise ValueError("The saved embedding update must match one SGD step")
    supervised = [(i, label) for i, label in enumerate(labels) if label != case["ignore_index"]]

    def losses(rows):
        if len(rows) != len(supervised) or any(len(scores) != len(case["symbols"]) for scores in rows):
            raise ValueError("The update sketch needs full logits for every supervised position")
        result = []
        for scores, (_, label) in zip(rows, supervised):
            peak = max(scores)
            result.append(log(fsum(exp(score - peak) for score in scores)) + peak - scores[label])
        return result

    before, after = losses(update["logits_before"]), losses(update["logits_after"])
    first = update["logits_before"][0]
    if any(abs(value - saved) > 1e-6 for value, saved in zip(first, case["lookup"]["first_logits"])):
        raise ValueError("The initial SEP scores must match the earlier prefix-only replay")
    readouts = {
        "update-sketch-shape": f"[1, {len(labels)}, {len(case['symbols'])}]",
        "update-sketch-loss-before": f"{fsum(before) / len(before):.4f}",
        "update-sketch-loss-after": f"{fsum(after) / len(after):.4f}",
        "update-sketch-prob-before": f"{exp(-before[0]):.2%}",
        "update-sketch-prob-after": f"{exp(-after[0]):.2%}",
        "update-sketch-coordinate": f"E[{row}, {column}]",
        "update-sketch-weight-before": f"{old:.8f}",
        "update-sketch-weight-after": f"{update['weight_after']:.8f}",
        "update-sketch-gradient": f"{update['gradient']:.8f}",
        "update-sketch-lr": f"{update['learning_rate']:.2f}",
        "update-sketch-weight-change": f"{change:+.8f}",
    }
    for (position, _), loss in zip(supervised, before):
        readouts[f"update-sketch-loss-{position}"] = f"{loss:.4f}"
    return readouts


def shifted_packet(case):
    symbols = case["symbols"]
    prefix = reversal_prefix(case)
    answer = [symbols[name] for name in reversed(case["problem"])] + [symbols["EOS"]]
    sequence = prefix + answer
    labels = sequence[1:]
    labels[:len(prefix) - 1] = [case["ignore_index"]] * (len(prefix) - 1)
    vocab = {id_: symbol for symbol, id_ in symbols.items()}
    diagram = {f"shift-source-{i}": vocab[id_] for i, id_ in enumerate(sequence)}
    diagram |= {f"shift-target-{i}": vocab[id_] for i, id_ in enumerate(sequence[1:])}
    diagram |= {f"shift-ignored-{i}": str(label) for i, label in enumerate(labels) if label == case["ignore_index"]}
    return diagram | attention_readouts(case["lookup"], prefix) | reversal_readouts(case, prefix) | update_sketch_readouts(case, labels) | {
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
    source = report["source"]
    identity = source["files"]["checkpoint"]
    checkpoint = root / source["bundle"] / identity["path"]
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != identity["sha256"]:
        raise ValueError(f"Text checkpoint differs from the archive: {checkpoint}")
    return checkpoint


def verify_lookup_checkpoint(root, case):
    lookup = case["lookup"]
    checkpoint = root / lookup["checkpoint"]
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != lookup["sha256"]:
        raise ValueError(f"Lookup checkpoint differs from the archive: {checkpoint}")
    return checkpoint


def replay_text_sketch(case, checkpoint):
    import torch
    from text_training_core import make_model

    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if (saved["seed"], saved["update"], saved["config"]) != (case["seed"], case["update"], case["config"]):
        raise ValueError("The matrix preview needs the archived seed, update, and model configuration")
    model = make_model(saved["seed"], saved["config"])
    model.load_state_dict(saved["model"])
    model.eval()
    matrix = case["matrix_preview"]
    ids = matrix["input_ids"]
    with torch.inference_mode():
        scores = model(torch.tensor([ids]))[0]
    torch.testing.assert_close(scores[-1], torch.tensor(case["first_logits"]), atol=1e-5, rtol=0)
    torch.testing.assert_close(scores[:, matrix["score_ids"]], torch.tensor(matrix["scores"]), atol=1e-5, rtol=0)
    torch.testing.assert_close(model.embedding.weight[ids, :3], torch.tensor(matrix["embedding"]), atol=1e-7, rtol=0)


def replay_training_update(case, model, batch):
    import torch
    from torch.nn.functional import cross_entropy

    update = case["update"]
    coordinate = tuple(update["coordinate"])
    labels = batch["labels"][0]
    supervised = labels != case["ignore_index"]
    optimizer = torch.optim.SGD(model.parameters(), lr=update["learning_rate"])
    before = model(batch["input_ids"], batch["attention_mask"])[0, supervised]
    cross_entropy(before, labels[supervised]).backward()
    gradient = model.token_embedding.weight.grad[coordinate]
    optimizer.step()
    with torch.inference_mode():
        after = model(batch["input_ids"], batch["attention_mask"])[0, supervised]
    for actual, expected in (
        (before, update["logits_before"]),
        (after, update["logits_after"]),
        (gradient, update["gradient"]),
        (model.token_embedding.weight[coordinate], update["weight_after"]),
    ):
        torch.testing.assert_close(actual, torch.tensor(expected), atol=1e-6, rtol=1e-5)


def replay_lookup(case, checkpoint):
    import torch

    from learning_core import VOCAB, collate_records, make_model

    lookup = case["lookup"]
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if (saved["seed"], saved["progress"]["step"], saved["model_config"]) != (lookup["seed"], lookup["step"], lookup["config"]):
        raise ValueError("The seed, step, or configuration differs from the recorded lookup")
    if dict(zip(VOCAB, range(len(VOCAB)))) != case["symbols"]:
        raise ValueError("The model vocabulary differs from the recorded lookup")
    model = make_model(seed=saved["seed"], **saved["model_config"])
    model.load_state_dict(saved["model"])
    model.eval()
    prefix = reversal_prefix(case)
    position = len(prefix) - 1
    columns = case["embedding_illustration_width"]
    hidden = []
    projected, before_output = [], []
    attention = model.blocks[0].attention

    def capture(_module, _inputs, outputs):
        hidden.append(outputs[0][0, position, :columns])

    hooks = [block.register_forward_hook(capture) for block in model.blocks]
    hooks.append(attention.qkv.register_forward_hook(lambda _m, _args, out: projected.append(out)))
    hooks.append(attention.output.register_forward_pre_hook(lambda _m, args: before_output.append(args[0])))
    try:
        with torch.inference_mode():
            scores = model(torch.tensor([prefix]))[0, position]
    finally:
        for hook in hooks:
            hook.remove()
    content = prefix[1:-1]
    batch = collate_records([{"id": "lookup", "group_id": "lookup", "content": content, "target": content[::-1]}])
    for key, expected in shifted_packet(case)["shift-packet"].items():
        if batch[key][0].tolist() != expected:
            raise ValueError(f"Replayed training input differs at {key}")
    with torch.inference_mode():
        training_scores = model(batch["input_ids"], batch["attention_mask"])[0, position]
    torch.testing.assert_close(training_scores, scores, atol=1e-6, rtol=1e-5)

    trace = lookup["attention"]
    q, k, v = projected[0][0].view(len(prefix), 3, attention.heads, attention.head_width)[:, :, 0, :].unbind(1)
    raw_rows = q[trace["queries"]] @ k.T / sqrt(attention.head_width)
    visible = torch.arange(len(prefix))[None, :] <= torch.tensor(trace["queries"])[:, None]
    weights = raw_rows.masked_fill(~visible, float("-inf")).softmax(dim=-1)
    head_rows = before_output[0][0, trace["queries"], :attention.head_width]
    torch.testing.assert_close(weights @ v, head_rows, atol=1e-6, rtol=1e-5)

    for actual, expected in (
        (model.token_embedding.weight, lookup["embedding_rows"]),
        (model.position_encoding[position, :columns], lookup["position_row"]),
        (torch.stack(hidden), lookup["block_rows"]),
        (scores, lookup["first_logits"]),
        (raw_rows, trace["scores"]),
        (v[:, 0], trace["value_first"]),
    ):
        torch.testing.assert_close(actual, torch.tensor(expected), atol=1e-6, rtol=1e-5)
    replay_training_update(case, model, batch)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dist", type=Path, help="check both editions against the calculated readouts")
    parser.add_argument("--repo", type=Path, help="verify the tokenizer, generation snapshots, and reversal checkpoint against their archives")
    parser.add_argument("--replay-lookup", action="store_true", help="rerun the matrix previews, attention, and training update using local PyTorch; requires --repo")
    args = parser.parse_args()
    if args.replay_lookup and not args.repo:
        parser.error("--replay-lookup requires --repo")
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
        text_checkpoint = verify_archive(args.repo, inputs["token"], results["token-prompt-ids"])
        checkpoint = verify_lookup_checkpoint(args.repo, inputs["shift"])
        if args.replay_lookup:
            sys.path.insert(0, str(args.repo.resolve() / "scripts"))
            from learning_core import configure_cpu

            configure_cpu(1)
            replay_text_sketch(inputs["token"], text_checkpoint)
            replay_lookup(inputs["shift"], checkpoint)
    if args.dist:
        verify_pages(args.dist, results)
        verify_pages(args.dist / "en", results)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
