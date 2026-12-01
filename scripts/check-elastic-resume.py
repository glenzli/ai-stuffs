"""Run a two-rank CPU DDP checkpoint and resume it as a single-process Transformer."""

import argparse
from datetime import timedelta
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
from tempfile import TemporaryDirectory
import warnings

import torch
import torch.distributed as dist
from torch.distributed import checkpoint as dcp
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Shard, distribute_tensor
from torch.multiprocessing import spawn
from torch.nn.functional import cross_entropy
from torch.nn.parallel import DistributedDataParallel

from learning_core import BOS, EOS, IGNORE_INDEX, PAD, configure_cpu, make_model


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs/evidence/elastic-resume"
PAGE = ROOT / "src/content/training-systems-deep.html"
RANKS = 2
MOMENTS = ("exp_avg", "exp_avg_sq")
ARMS = ("full", "no-adam", "stale-cursor", "mean-of-means")


def make_training(spec):
    model = make_model(spec["seed"], **spec["model"]).double()
    optimizer = torch.optim.AdamW(model.parameters(), **spec["adamw"])
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, **spec["scheduler"])
    return model, optimizer, scheduler


def make_batch(spec, indices):
    length = spec["model"]["max_seq_len"]
    inputs, labels = [], []
    for index in indices:
        tokens = spec["tape"][index]
        padding = length - len(tokens) - 1
        assert padding >= 0
        inputs.append([BOS, *tokens, *([PAD] * padding)])
        labels.append([*tokens, EOS, *([IGNORE_INDEX] * padding)])
    return torch.tensor(inputs), torch.tensor(labels)


def one_update(model, optimizer, scheduler, spec, cursor, *, mean_of_means=False):
    width = spec["samples_per_update"]
    all_samples = list(range(cursor, cursor + width))
    distributed = dist.is_initialized()
    world = dist.get_world_size() if distributed else 1
    rank = dist.get_rank() if distributed else 0
    assert width % world == 0 and width % RANKS == 0
    chunk = width // world
    data, labels = make_batch(spec, all_samples[rank*chunk:(rank+1)*chunk])
    optimizer.zero_grad(set_to_none=True)
    logits = model(data)
    losses = cross_entropy(logits.flatten(0, 1), labels.flatten(), ignore_index=IGNORE_INDEX, reduction="none").view_as(labels)
    valid = labels.ne(IGNORE_INDEX)
    global_count = valid.sum()
    global_sum = losses.detach().sum()
    if distributed:
        dist.all_reduce(global_count)
        dist.all_reduce(global_sum)
    assert global_count.item() > 0
    objective = losses.sum() * world / global_count
    if mean_of_means:
        assert not distributed
        # Emulate DDP averaging two locally normalized gradients on the same logical batch.
        local_counts = valid.chunk(RANKS)
        objective = torch.stack([group.sum() / mask.sum() for group, mask in zip(losses.chunk(RANKS), local_counts)]).mean()
    lr = optimizer.param_groups[0]["lr"]
    objective.backward()
    original = model.module if distributed else model
    gradients = {name: p.grad.detach().clone() for name, p in original.named_parameters()}
    optimizer.step()
    scheduler.step()
    return {"samples": all_samples, "tokens": global_count.item(), "lr": lr,
            "loss": float(global_sum / global_count), "gradients": gradients}


def state_at(model, optimizer, scheduler, cursor):
    return {
        "model": {name: p.detach().clone() for name, p in model.named_parameters()},
        "adam": {name: {key: value.clone() for key, value in optimizer.state[p].items()}
                 for name, p in model.named_parameters()},
        "control": json.dumps({"cursor": cursor, "scheduler": scheduler.state_dict(), "lr": optimizer.param_groups[0]["lr"]}),
    }


def save_shards(state, mesh, path):
    weights = {name: distribute_tensor(t, mesh, [Shard(0)]) for name, t in state["model"].items()}
    moments = {name: {key: distribute_tensor(t, mesh, [Shard(0)]) if key in MOMENTS else t
                      for key, t in group.items()} for name, group in state["adam"].items()}
    embedding = weights["token_embedding.weight"]
    assert embedding.to_local().numel() * RANKS == embedding.numel()
    dcp.save({"model": weights, "adam": moments, "control": state["control"]}, checkpoint_id=path)
    return list(embedding.to_local().shape)


def distributed_reference(rank, spec, path):
    configure_cpu()
    os.environ["GLOO_SOCKET_IFNAME"] = "lo0" if platform.system() == "Darwin" else "lo"
    dist.init_process_group("gloo", init_method=(path / "rendezvous").as_uri(), rank=rank, world_size=RANKS,
                            timeout=timedelta(seconds=25))
    try:
        mesh = init_device_mesh("cpu", (RANKS,))
        model, optimizer, scheduler = make_training(spec)
        ddp = DistributedDataParallel(model)
        width, saved = spec["samples_per_update"], spec["save_after_updates"]
        references = []
        for step in range(saved + spec["resume_updates"]):
            current = one_update(ddp, optimizer, scheduler, spec, step * width)
            state = state_at(model, optimizer, scheduler, (step+1)*width)
            if step+1 == saved:
                shape = save_shards(state, mesh, path / "pieces")
                if rank == 0:
                    torch.save({"state": state, "embedding_shard_shape": shape}, path / "at-boundary.pt")
            if step >= saved and rank == 0:
                references.append({**current, "state": state})
        if rank == 0:
            torch.save(references, path / "uninterrupted.pt")
    finally:
        dist.destroy_process_group()


def load_full_state(path, spec):
    # Allocate dense destination buffers from the model configuration alone.
    model, _, _ = make_training(spec)
    output = {"model": {name: torch.empty_like(p) for name, p in model.named_parameters()},
              "adam": {name: {"step": torch.empty((), dtype=torch.float32),
                              **{key: torch.empty_like(p) for key in MOMENTS}}
                       for name, p in model.named_parameters()},
              "control": ""}
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*torch.distributed is unavailable or uninitialized.*")
        dcp.load(output, checkpoint_id=path)
    return output


def verify_boundary(output, boundary, spec):
    assert output["control"] == boundary["control"]
    control = json.loads(output["control"])
    assert control["cursor"] == spec["save_after_updates"] * spec["samples_per_update"]
    assert control["scheduler"]["last_epoch"] == spec["save_after_updates"]
    count = 0
    for name, param in boundary["model"].items():
        assert torch.equal(param, output["model"][name])
        count += 1
        for key, moment in boundary["adam"][name].items():
            assert torch.equal(moment, output["adam"][name][key])
            count += 1
    return count


def train_after_load(spec, source, arm):
    model, optimizer, scheduler = make_training(spec)
    model.load_state_dict(source["model"])
    control = json.loads(source["control"])
    optimizer.param_groups[0]["lr"] = control["lr"]
    scheduler.load_state_dict(control["scheduler"])
    if arm != "no-adam":
        for name, param in model.named_parameters():
            optimizer.state[param] = {key: value.clone() for key, value in source["adam"][name].items()}
    cursor = control["cursor"]
    if arm == "stale-cursor":
        cursor -= spec["samples_per_update"]
    width = spec["samples_per_update"]
    for _ in range(spec["resume_updates"]):
        current = one_update(model, optimizer, scheduler, spec, cursor, mean_of_means=arm == "mean-of-means")
        cursor += width
        yield {**current, "state": state_at(model, optimizer, scheduler, cursor)}


def diff_tensors(a, b):
    assert a.keys() == b.keys()
    return max(float((a[k] - b[k]).abs().max()) for k in a)


def compare_reference(spec, expected, actual):
    steps = []
    for before, after in zip(expected, actual, strict=True):
        model_diff = diff_tensors(before["state"]["model"], after["state"]["model"])
        adam_diff = max(diff_tensors(m, after["state"]["adam"][k]) for k, m in before["state"]["adam"].items())
        step = {k: after[k] for k in ("samples", "tokens", "lr", "loss")}
        step.update(loss_diff=abs(before["loss"] - after["loss"]), model_diff=model_diff,
                    gradient_diff=diff_tensors(before["gradients"], after["gradients"]), adam_diff=adam_diff)
        assert all(math.isfinite(v) for v in step.values() if isinstance(v, float))
        steps.append(step)
    assert len(steps) == spec["resume_updates"]
    return steps


def run(spec):
    assert dist.is_gloo_available(), "This replay needs a PyTorch CPU build with Gloo"
    assert len(spec["tape"]) == spec["samples_per_update"] * (spec["save_after_updates"] + spec["resume_updates"])
    configure_cpu()
    with TemporaryDirectory(prefix="wiki-elastic-resume-") as temp:
        path = Path(temp)
        spawn(distributed_reference, args=(spec, path), nprocs=RANKS, join=True)
        boundary = torch.load(path / "at-boundary.pt", map_location="cpu", weights_only=True)
        references = torch.load(path / "uninterrupted.pt", map_location="cpu", weights_only=True)
        loaded = load_full_state(path / "pieces", spec)
        exact_tensor_count = verify_boundary(loaded, boundary["state"], spec)
        results = {arm: compare_reference(spec, references, train_after_load(spec, loaded, arm)) for arm in ARMS}
    eps = spec["atol"]
    for original, result in zip(references, results["full"], strict=True):
        assert all(original[k] == result[k] for k in ("samples", "tokens", "lr"))
        assert max(result[k] for k in ("loss_diff", "model_diff", "gradient_diff", "adam_diff")) < eps
    assert results["no-adam"][0]["loss_diff"] < eps and results["no-adam"][0]["gradient_diff"] < eps
    assert results["stale-cursor"][0]["samples"] != results["full"][0]["samples"]
    assert results["mean-of-means"][0]["loss_diff"] < eps and results["mean-of-means"][0]["gradient_diff"] > eps
    assert all(results[arm][0]["model_diff"] > eps for arm in ARMS[1:])
    return {"inputs_sha256": hashlib.sha256((EVIDENCE / "inputs.json").read_bytes()).hexdigest(),
            "environment": {"python": platform.python_version(), "torch": str(torch.__version__), "machine": platform.machine()},
            "parameters": sum(t.numel() for t in loaded["model"].values()), "exact_tensor_count": exact_tensor_count,
            "embedding_shard_shape": boundary["embedding_shard_shape"], "cursor": json.loads(loaded["control"])["cursor"],
            "uninterrupted": [{k: row[k] for k in ("samples", "tokens", "loss", "lr")} for row in references],
            "arms": results}


def compare_saved(actual, expected, tolerance):
    if isinstance(expected, float):
        assert math.isclose(actual, expected, abs_tol=tolerance, rel_tol=1e-8), (actual, expected)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected.keys() - {"environment"}:
            compare_saved(actual[key], expected[key], tolerance)
    elif isinstance(expected, list):
        for a, b in zip(actual, expected, strict=True):
            compare_saved(a, b, tolerance)
    else:
        assert actual == expected, (actual, expected)


def verify_page(result, tolerance):
    def readout(value):
        return "≤ 1e−12" if value < tolerance else f"{value:.2e}"

    source = PAGE.read_text()
    actual = re.findall(r'<tr data-resume-arm="([a-z-]+)">(.*?)</tr>', source, re.S)
    assert [name for name, _ in actual] == list(ARMS)
    for name, row in actual:
        step = result["arms"][name][0]
        expected = [str(step["tokens"]), readout(step["loss_diff"]), readout(step["model_diff"])]
        assert re.findall(r"<td>([^<]+)</td>", row) == expected, (name, expected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true", help="write the evidence report once")
    args = parser.parse_args()
    inputs = json.loads((EVIDENCE / "inputs.json").read_text())
    report = EVIDENCE / "results.json"
    result = run(inputs)
    if args.record:
        with report.open("x") as out:
            json.dump(result, out, ensure_ascii=False, indent=2)
            out.write("\n")
    else:
        compare_saved(result, json.loads(report.read_text()), inputs["atol"])
        verify_page(result, inputs["atol"])
    print(json.dumps({"recorded": args.record, "tensors": result["exact_tensor_count"],
                      "next_tokens": result["uninterrupted"][0]["tokens"],
                      "first_update": {name: updates[0] for name, updates in result["arms"].items()}}, ensure_ascii=False))
