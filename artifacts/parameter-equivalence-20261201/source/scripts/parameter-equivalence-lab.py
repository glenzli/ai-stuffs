"""Replay a neuron permutation and two midpoint constructions on frozen decoders."""

from copy import deepcopy
import importlib.util
import math
from pathlib import Path

import torch

from mechanism_lab import parse_cli, read_json, require, save_evidence, verify_evidence


SCHEMA = "parameter-equivalence-v1"
ARMS = ("original", "permuted", "unaligned_midpoint", "aligned_midpoint")
SPLITS = ("recall", "paraphrase", "unseen_pair")
TOLERANCE = 1e-8


def input_loader():
    path = Path(__file__).with_name("model-editing-lab.py")
    spec = importlib.util.spec_from_file_location("editing_input_loader", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def permute_mlp(model, orders):
    for block, order in zip(model.blocks, orders, strict=True):
        first, _, second = block.mlp
        first.weight.copy_(first.weight.index_select(0, order))
        first.bias.copy_(first.bias.index_select(0, order))
        second.weight.copy_(second.weight.index_select(1, order))


def midpoint(left, right):
    result = deepcopy(left)
    for target, other in zip(result.parameters(), right.parameters(), strict=True):
        target.lerp_(other, 0.5)
    return result


def summarize(rows):
    return {
        arm: {
            scope: {
                "correct": sum(row["arms"][arm]["exact"] for row in group),
                "n": len(group),
                "max_logit_error": max(row["arms"][arm]["max_logit_error"] for row in group),
            }
            for scope, group in [("all", rows)] + [(split, [row for row in rows if row["split"] == split]) for split in SPLITS]
        }
        for arm in ARMS
    }


@torch.no_grad()
def measure_seed(lab, original, data, probe_splits):
    orders = [torch.arange(block.mlp[0].out_features - 1, -1, -1) for block in original.blocks]
    permuted = deepcopy(original)
    permute_mlp(permuted, orders)
    aligned = deepcopy(permuted)
    permute_mlp(aligned, [order.argsort() for order in orders])
    restored = lab.state_sha(aligned.state_dict()) == lab.state_sha(original.state_dict())
    require(restored, f"Seed {data['seed']} inverse permutation failed to restore the checkpoint")
    models = {"original": original, "permuted": permuted, "unaligned_midpoint": midpoint(original, permuted),
              "aligned_midpoint": midpoint(original, aligned)}
    original_parameters = list(original.parameters())
    distance_squared = sum(float((a - b).square().sum()) for a, b in
                           zip(original_parameters, permuted.parameters(), strict=True))
    reference_norm_squared = sum(float(a.square().sum()) for a in original_parameters)

    rows = []
    for split in SPLITS:
        prompts = probe_splits[split]
        # Observe the next-token distribution at a common, valid wrapper prefix.
        forced = [list(prompt.tokens) + [lab.PROTOCOLS["revised"][0]] for prompt in prompts]
        tokens = torch.tensor([[lab.TOKEN[token] for token in prefix] for prefix in forced])
        generated = {arm: lab.generate(model, prompts) for arm, model in models.items()}
        logits = {arm: model(tokens)[:, -1] for arm, model in models.items()}
        for index, prompt in enumerate(prompts):
            codes = lab.target_codes(prompt, data["legacy_facts"])
            expected = list(lab.completion(codes, "revised"))
            observations = {}
            for arm in ARMS:
                values = logits[arm][index]
                output = generated[arm][index]
                observations[arm] = {"output": output, "exact": output == expected, "logits": values.tolist(),
                                     "max_logit_error": float((values - logits["original"][index]).abs().max())}
            for arm in ("permuted", "aligned_midpoint"):
                require(observations[arm]["max_logit_error"] <= TOLERANCE
                        and observations[arm]["output"] == observations["original"]["output"],
                        f"Equivalent arm {arm} changed the behavior of {prompt.id}")
            rows.append({"seed": data["seed"], "split": split, "probe_id": prompt.id, "prompt": list(prompt.tokens),
                         "forced_prefix": forced[index], "expected": expected, "arms": observations})
    return {"seed": data["seed"], "relative_parameter_l2": math.sqrt(distance_squared / reference_norm_squared),
            "hidden_orders": [order.tolist() for order in orders], "inverse_restores_state": restored,
            "results": summarize(rows)}, rows


def measure(input_dir):
    loader = input_loader()
    lab, sources, inputs, prior, datasets = loader.load_inputs(input_dir)
    lab.learning_core.configure_cpu(1)
    results, evidence = [], []
    for record, data in zip(prior["seeds"], datasets, strict=True):
        _, _, probes, _ = lab.verify_partitions(data)
        original, checkpoint = loader.load_model(lab, input_dir, record)
        inputs["files"][checkpoint["path"]] = checkpoint
        result, rows = measure_seed(lab, original, data, probes)
        results.append(result)
        evidence.extend(rows)
    report = {"schema": SCHEMA, "status": "passed", "inputs": inputs, "input_sources_sha256": sources,
              "runtime": {**lab.learning_core.environment_metadata(), "dtype": "float64"},
              "design": {"checkpoint": loader.CHECKPOINT, "model": lab.MODEL_CONFIG, "vocabulary": list(lab.VOCAB),
                         "arms": list(ARMS), "splits": list(SPLITS), "logit_tolerance": TOLERANCE,
                         "permutation": "Reverse MLP hidden units in every block, preserving the residual coordinates.",
                         "readout": "Full-vocabulary logits after the fixed revised-wrapper prefix.",
                         "target": "Legacy codes and revised wrapper, as trained in C0F1."},
              "seeds": results, "aggregate": summarize(evidence)}
    return report, {"evaluation.jsonl": evidence}


if __name__ == "__main__":
    args = parse_cli(__doc__, input_dir=True)
    report, streams = measure(args.input_dir)
    if args.verify:
        saved = read_json(args.verify / "report.json")
        require(saved["snapshots"] == {}, "Weight inputs belong to the source bundle")
        verify_evidence(args.verify, saved, report, streams)
        print(f"Verified {args.verify} from frozen upstream weights")
    else:
        args.out_dir.mkdir(parents=True, exist_ok=False)
        save_evidence(args.out_dir, report, streams)
        print(f"Wrote {args.out_dir}")
