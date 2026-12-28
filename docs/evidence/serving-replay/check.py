"""Check the serving replay with Python's standard library; optionally rerun both forwards."""
import argparse
from decimal import Decimal
import hashlib
from html.parser import HTMLParser
from itertools import zip_longest
import json
import math
from pathlib import Path
import subprocess


def first_difference(left, right):
    return next((index for index, (a, b) in enumerate(zip_longest(left, right), 1)
                 if a != b), None)


def readouts(report):
    source = report["cases"]["reference"]
    newline = report["cases"]["newline"]
    input_difference = first_difference(source["input_ids"], newline["input_ids"])
    output_difference = first_difference(source["generation"]["tokens"], newline["generation"]["tokens"])
    if input_difference is None or output_difference is None:
        raise ValueError("Expected a difference in the fixed input and in its greedy output")
    if source["generation"]["prompt"] != report["request"]:
        raise ValueError("Reference prompt differs from the fixed request")
    if newline["generation"]["prompt"] != report["request"] + report["appended_text"]:
        raise ValueError("Template replay differs from the fixed request plus its suffix")
    fields = {"input-difference": str(input_difference), "output-difference": str(output_difference)}
    for name, case in (("reference", source), ("newline", newline)):
        logits = case["first_logits"]
        if len(logits) != report["model"]["config"]["vocab_size"] or not all(map(math.isfinite, logits)):
            raise ValueError(f"{name}: invalid first logits")
        top, second, *_ = sorted(range(len(logits)), key=lambda index: (-logits[index], index))
        generation = case["generation"]
        if generation["tokens"][0] != top:
            raise ValueError(f"{name}: first greedy token disagrees with the logits")
        if generation["terminated"] or len(generation["tokens"]) != 48:
            raise ValueError(f"{name}: expected the fixed 48-token replay without EOS")
        fields.update({
            f"{name}-ids": ", ".join(map(str, case["input_ids"])),
            f"{name}-top": str(top),
            f"{name}-logit": f"{logits[top]:.6f}",
            f"{name}-margin": f"{logits[top] - logits[second]:.6f}",
            f"{name}-text": generation["text"][:8],
        })

    high, low = map(Decimal, report["near_tie"]["logits"])
    epsilon = Decimal(report["near_tie"]["epsilon"])
    if not low < high or not high - epsilon < low + epsilon:
        raise ValueError("The near-tie illustration must flip the top choice")
    fields.update({
        "toy-gap": f"{high - low:.3f}",
        "toy-bound": f"{2 * epsilon:.3f}",
        "toy-new-high": f"{high - epsilon:.3f}",
        "toy-new-low": f"{low + epsilon:.3f}",
    })
    return fields


def checked_bytes(file, sha256):
    data = file.read_bytes()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError(f"File identity changed: {file}")
    return data


def encoded_prompt(prompt, tokenizer, context):
    # Independent replay of the saved byte-BPE merge list.
    ids = [byte + 3 for byte in prompt.encode("utf-8")]
    for rule in tokenizer["merges"]:
        merged = []
        position = 0
        while position < len(ids):
            if ids[position:position + 2] == rule["pair"]:
                merged.append(rule["id"])
                position += 2
            else:
                merged.append(ids[position])
                position += 1
        ids = merged
    return ([tokenizer["special"]["bos"]] + ids)[-context:]


def verify_bundle(report, root):
    source = report["source"]
    bundle = root / source["bundle"]
    paths = {role: bundle / identity["path"] for role, identity in source["files"].items()}
    checked_bytes(paths["checkpoint"], source["files"]["checkpoint"]["sha256"])
    tokenizer = json.loads(checked_bytes(paths["tokenizer"], source["files"]["tokenizer"]["sha256"]))
    archive = json.loads(checked_bytes(bundle / "report.json", source["report_sha256"]))
    run = next(run for run in archive["reports"]["text"]["runs"] if run["seed"] == report["model"]["seed"])
    original = next(row for row in run["generations"]["learned"] if row["prompt"] == report["request"])
    if report["cases"]["reference"]["generation"] != original:
        raise ValueError("The reference trace does not match the archived greedy output")
    vocab_size = report["model"]["config"]["vocab_size"]
    context = report["model"]["config"]["context"]
    if tokenizer["vocab_size"] != vocab_size:
        raise ValueError("The checkpoint and tokenizer vocabulary sizes differ")
    for name, case in report["cases"].items():
        generation = case["generation"]
        if encoded_prompt(generation["prompt"], tokenizer, context) != case["input_ids"]:
            raise ValueError(f"{name}: saved input IDs disagree with the bundled tokenizer")
        tokens = generation["tokens"]
        if any(token < 0 or token >= vocab_size for token in tokens) or tokenizer["special"]["eos"] in tokens:
            raise ValueError(f"{name}: the saved output has an invalid ID or an early EOS")
        pieces = tokenizer["vocabulary_hex"]
        decoded = b"".join(bytes.fromhex(pieces[str(token)]) for token in tokens if token >= 3)
        if decoded.decode("utf-8", errors="replace") != generation["text"]:
            raise ValueError(f"{name}: the saved text disagrees with the generated IDs")
    return paths


def replay_model(report, python, root, paths):
    script = root / "scripts/text-inference.py"
    for name, saved in report["cases"].items():
        command = [str(python), "-B", str(script), "--trace-first",
                   "--checkpoint", str(paths["checkpoint"]), "--tokenizer", str(paths["tokenizer"]),
                   "--prompt", saved["generation"]["prompt"]]
        actual = json.loads(subprocess.check_output(command, cwd=root, text=True))
        if actual["inputs"] != report["source"]["files"] or actual["model"] != report["model"]:
            raise ValueError(f"{name}: replay model or tokenizer differs from the saved trace")
        for key in ("input_ids", "generation"):
            if actual[key] != saved[key]:
                raise ValueError(f"{name}: replay differs in {key}")
        logits = actual["first_logits"]
        error = max(abs(a - b) for a, b in zip(logits, saved["first_logits"], strict=True))
        if error > report["logit_atol"]:
            raise ValueError(f"{name}: first-logit error {error:g} exceeds the saved tolerance")
        print(f"{name}: replayed on CPU, max first-logit error {error:g}")


class PageReadouts(HTMLParser):
    def __init__(self):
        super().__init__()
        self.values = {}
        self.current = None

    def handle_starttag(self, tag, attrs):
        if tag == "code":
            self.current = dict(attrs).get("data-serving-replay")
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


def verify_page(page, expected):
    parser = PageReadouts()
    parser.feed(page.read_text(encoding="utf-8"))
    actual = {name: value.strip() for name, value in parser.values.items()}
    if actual != expected:
        mismatch = sorted(key for key in expected.keys() | actual.keys() if expected.get(key) != actual.get(key))
        raise ValueError(f"{page}: mismatched serving replay readouts: {', '.join(mismatch)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, help="verify the local checkpoint, tokenizer, and original report")
    parser.add_argument("--dist", type=Path, help="verify both built language editions")
    parser.add_argument("--replay", type=Path, metavar="PYTHON", help="rerun inference with a local PyTorch interpreter")
    args = parser.parse_args()
    report = json.loads(Path(__file__).with_name("report.json").read_text(encoding="utf-8"))
    if report["schema"] != "wiki-serving-replay-v1":
        raise ValueError("Unrecognized serving replay schema")
    values = readouts(report)
    if args.repo or args.replay:
        root = (args.repo or Path.cwd()).resolve()
        paths = verify_bundle(report, root)
        if args.replay:
            replay_model(report, args.replay.absolute(), root, paths)
    if args.dist:
        for edition in (args.dist, args.dist / "en"):
            verify_page(edition / "inference-engine.html", values)
    print(json.dumps(values, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
