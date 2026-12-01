"""Fit and check a frozen SwiGLU layer with a trainable per-weight mask."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import fmean

import numpy as np
import torch
from torch.nn import functional as F

from learning_core import configure_cpu, environment_metadata


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs/evidence/deletion-tuning"
PAGE = ROOT / "src/content/posttraining.html"
METHODS = ("base", "learned", "wanda", "random")
DTYPE = torch.float64


def generator(seed, stream):
    return torch.Generator().manual_seed(seed * 100 + stream)


def response(inputs, gate, up, down):
    hidden = F.silu(F.linear(inputs, gate)) * F.linear(inputs, up)
    return F.linear(hidden, down)


def retain_mask(weight, deleted):
    keep = torch.ones_like(weight, dtype=torch.bool)
    keep.view(-1)[deleted] = False
    return keep


def squared_error(observed, expected):
    return (observed - expected).square().mean()


def fit_mask(spec, seed, gate, up, down, train, target, importance_order):
    start = torch.full_like(gate, spec["initial_logit"])
    start.view(-1)[importance_order[:spec["initial_deletions"]]] *= -1
    start += spec["initial_noise"] * torch.randn(gate.shape, generator=generator(seed, 4), dtype=DTYPE)
    logits = torch.nn.Parameter(start)
    optimizer = torch.optim.Adam([logits], lr=spec["lr"], foreach=False)

    def objective(scores, alpha):
        masked = gate * torch.sigmoid(alpha * scores)
        return squared_error(response(train, masked, up, down), target) - spec["keep_regularizer"] * masked.square().sum()

    # One centered difference probes the same soft-mask objective used below.
    index = int(gate.abs().argmax())
    step = torch.zeros_like(gate)
    step.view(-1)[index] = 1e-6
    early = spec["alpha_start"]
    derivative, = torch.autograd.grad(objective(logits, early), logits)
    with torch.no_grad():
        centered = (objective(logits + step, early) - objective(logits - step, early)) / 2e-6
        derivative_error = float((derivative.view(-1)[index] - centered).abs())
    assert derivative_error < 1e-8

    for update in range(spec["steps"]):
        alpha = early + (spec["alpha_end"] - early) * update / (spec["steps"] - 1)
        optimizer.zero_grad(set_to_none=True)
        objective(logits, alpha).backward()
        optimizer.step()

    def tensor_bytes(tensor):
        return tensor.numel() * tensor.element_size()

    accounting = {"logits": tensor_bytes(logits), "gradient": tensor_bytes(logits.grad),
                  "adam_moments": sum(tensor_bytes(optimizer.state[logits][name]) for name in ("exp_avg", "exp_avg_sq")),
                  "adam_step": tensor_bytes(optimizer.state[logits]["step"])}
    return logits.detach(), derivative_error, accounting


def run_seed(spec, seed):
    hidden, output = spec["hidden_width"], spec["output_width"]
    scales = torch.tensor(spec["input_scales"], dtype=DTYPE)
    features = scales.numel()
    layers = generator(seed, 0)
    gate = torch.randn((hidden, features), generator=layers, dtype=DTYPE) / math.sqrt(features)
    up = torch.randn(gate.shape, generator=layers, dtype=DTYPE) / math.sqrt(features)
    down = torch.randn((output, hidden), generator=layers, dtype=DTYPE) / math.sqrt(hidden)
    train = torch.randn((spec["training_rows"], features), generator=generator(seed, 1), dtype=DTYPE) * scales
    test = torch.randn((spec["test_rows"], features), generator=generator(seed, 2), dtype=DTYPE) * scales
    teacher = torch.randperm(gate.numel(), generator=generator(seed, 3))[:spec["teacher_deletions"]]
    target_gate = gate * retain_mask(gate, teacher)
    target_train = response(train, target_gate, up, down)
    target_test = response(test, target_gate, up, down)
    original = response(test, gate, up, down)
    importance_order = (gate.abs() * train.norm(dim=0)).view(-1).argsort(stable=True)

    logits, derivative_error, accounting = fit_mask(spec, seed, gate, up, down, train, target_train, importance_order)
    learned = logits > 0
    deleted = (~learned).view(-1).nonzero().flatten()
    k = deleted.numel()
    wanda = retain_mask(gate, importance_order[:k])
    random_source = generator(seed, 5)
    random_masks = [retain_mask(gate, torch.randperm(gate.numel(), generator=random_source)[:k])
                    for _ in range(spec["random_trials"])]
    assert all(int((~keep).sum()) == k for keep in [wanda, *random_masks])

    packed = np.packbits(learned.numpy().reshape(-1), bitorder="little")
    restored = np.unpackbits(packed, count=gate.numel(), bitorder="little").reshape(learned.shape)
    restored = torch.from_numpy(restored.astype(bool))
    assert torch.equal(restored, learned)
    hard_outputs = response(test, gate * restored, up, down)
    soft_outputs = response(test, gate * torch.sigmoid(spec["alpha_end"] * logits), up, down)
    assert torch.equal(hard_outputs, response(test, gate * learned, up, down))

    def scores(outputs):
        return {"task_mse": float(squared_error(outputs, target_test)),
                "output_drift_mse": float(squared_error(outputs, original))}

    random_scores = [scores(response(test, gate * keep, up, down)) for keep in random_masks]
    methods = {"base": scores(original), "learned": scores(hard_outputs),
               "wanda": scores(response(test, gate * wanda, up, down)),
               "random": {key: fmean(row[key] for row in random_scores) for key in random_scores[0]}}
    zero = torch.zeros((1, features), dtype=DTYPE)
    desired_at_zero = torch.tensor([spec["unreachable_output_at_zero"]], dtype=DTYPE)
    assert torch.count_nonzero(response(zero, gate * learned, up, down)) == 0
    assert torch.count_nonzero(response(zero, target_gate, up, down)) == 0
    return {"seed": seed, "deleted": deleted.tolist(), "teacher_deleted": sorted(teacher.tolist()),
            "wanda_deleted": sorted(importance_order[:k].tolist()), "methods": methods,
            "random_trials": random_scores, "soft_hard_output_mse": float(squared_error(soft_outputs, hard_outputs)),
            "gradient_check_error": derivative_error, "training_bytes": accounting, "hard_mask_bytes": packed.nbytes,
            "unreachable_mse_at_zero": float(squared_error(torch.zeros_like(desired_at_zero), desired_at_zero))}


def run(spec):
    configure_cpu()
    seeds = [run_seed(spec, seed) for seed in spec["seeds"]]
    accounting = seeds[0]["training_bytes"]
    assert all(row["training_bytes"] == accounting for row in seeds)
    assert all(row["hard_mask_bytes"] == seeds[0]["hard_mask_bytes"] for row in seeds)
    return {"environment": environment_metadata(),
            "inputs_sha256": hashlib.sha256((EVIDENCE / "inputs.json").read_bytes()).hexdigest(),
            "means": {method: {metric: fmean(row["methods"][method][metric] for row in seeds)
                               for metric in seeds[0]["methods"][method]} for method in METHODS},
            "seeds": seeds}


def compare(actual, frozen):
    if isinstance(frozen, dict):
        assert actual.keys() == frozen.keys()
        for key in frozen.keys() - {"environment"}:
            compare(actual[key], frozen[key])
    elif isinstance(frozen, list):
        for left, right in zip(actual, frozen, strict=True):
            compare(left, right)
    elif isinstance(frozen, float):
        assert math.isclose(actual, frozen, rel_tol=1e-8, abs_tol=1e-12), (actual, frozen)
    else:
        assert actual == frozen, (actual, frozen)


def verify_page(report):
    source = PAGE.read_text()
    rows = re.findall(r'<tr data-deletion-method="([a-z]+)">(.*?)</tr>', source, re.S)
    assert [method for method, _ in rows] == list(METHODS)
    for method, row in rows:
        values = report["means"][method]
        expected = [f"{values[key]:.6f}" for key in ("task_mse", "output_drift_mse")]
        assert re.findall(r"<td>([^<]+)</td>", row) == expected, (method, expected)
    first = report["seeds"][0]
    expected = {"hard-mask": str(first["hard_mask_bytes"]),
                **{k.replace("_", "-"): f"{v:,}" for k, v in first["training_bytes"].items()}}
    assert dict(re.findall(r'data-deletion-bytes="([a-z-]+)">([\d,]+)</', source)) == expected


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true", help="write the evidence report once")
    options = parser.parse_args()
    report = run(json.loads((EVIDENCE / "inputs.json").read_text()))
    path = EVIDENCE / "results.json"
    if options.record:
        with path.open("x") as out:
            json.dump(report, out, ensure_ascii=False, indent=2)
            out.write("\n")
    else:
        compare(report, json.loads(path.read_text()))
        verify_page(report)
    print(json.dumps({"means": report["means"], "deleted_per_seed": [len(row["deleted"]) for row in report["seeds"]],
                      "training_bytes": report["seeds"][0]["training_bytes"],
                      "hard_mask_bytes": report["seeds"][0]["hard_mask_bytes"]}, ensure_ascii=False))
