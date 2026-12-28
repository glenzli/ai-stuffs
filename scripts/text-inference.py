"""Load this project's saved small text model and tokenizer; no downloads."""
import argparse
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import platform
import torch
import learning_core as runtime
import text_training_core as core

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument("--tokenizer", type=Path, required=True)
parser.add_argument("--prompt", required=True)
parser.add_argument("--trace-first", action="store_true", help="Include the actual input IDs and the first vocabulary logits.")
args = parser.parse_args()
# Resolve identities against the bundle, so a same-size foreign tokenizer is rejected.
bundle = args.checkpoint.resolve().parent.parent
checksums = dict((name, sha) for sha, name in (line.split("  ", 1) for line in (bundle / "SHA256SUMS").read_text().splitlines()))
identities = {}
for role, file in (("checkpoint", args.checkpoint), ("tokenizer", args.tokenizer)):
    relative = str(file.resolve().relative_to(bundle))
    digest = hashlib.sha256(file.read_bytes()).hexdigest()
    if digest != checksums.get(relative):
        raise ValueError(f"File does not match the saved bundle identity: {relative}")
    identities[role] = {"path": relative, "sha256": digest}
runtime.configure_cpu(1)
saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
tokenizer = json.loads(args.tokenizer.read_text())
if saved["config"]["vocab_size"] != tokenizer["vocab_size"]:
    raise ValueError("checkpoint and tokenizer vocabulary differ")
model = core.make_model(saved["seed"], saved["config"])
model.load_state_dict(saved["model"]); model.eval()
first_step = {}


def capture_first_step(_model, inputs, output):
    if first_step:
        return
    logits = output[0, -1]
    first_step.update(input_ids=inputs[0][0].tolist(), first_logits=logits.tolist(),
                      device=str(logits.device), dtype=str(logits.dtype).removeprefix("torch."))


with model.register_forward_hook(capture_first_step) if args.trace_first else nullcontext():
    result = core.generate(model, args.prompt, tokenizer)
if args.trace_first:
    result = {
        "inputs": identities,
        "model": {key: saved[key] for key in ("seed", "update", "config")},
        "runtime": {
            "python": platform.python_version(),
            "pytorch": str(torch.__version__),
            "platform": platform.platform(),
            "device": first_step["device"],
            "dtype": first_step["dtype"],
            "threads": torch.get_num_threads(),
        },
        "input_ids": first_step["input_ids"],
        "first_logits": first_step["first_logits"],
        "generation": result,
    }
print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
