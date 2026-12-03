"""Compare fine-tuning a decoder with training its first-order Taylor model."""

from copy import deepcopy
from functools import partial
import importlib.util
from pathlib import Path
import sys

import torch
from torch import nn
from torch.func import functional_call, jvp
from torch.nn.attention import SDPBackend, sdpa_kernel

import learning_core
from mechanism_lab import identity, parse_cli, read_json, require, save_evidence, verify_evidence


SCHEMA = "finetuning-linearization-v1"
SEEDS = (11, 29, 47)
TRAINED_ARMS = ("head_only", "tangent", "nonlinear")
ARMS = ("base", *TRAINED_ARMS)
CURVE_SPLITS = ("paraphrase", "unseen_pair")
EVALUATION_SPLITS = ("recall", "seen_pair", *CURVE_SPLITS)
SCORES = ("forced_first_code", "content", "format", "exact")
FRACTIONS = (0.001, 0.01, 0.03, 0.10, 0.25, 0.50, 1.0)
HEAD = "head.weight"


class DecoderLinearization:
    def __init__(self, base):
        self.base = base
        self.origin = {name: value.detach() for name, value in base.named_parameters()}
        self.buffers = dict(base.named_buffers())

    def exact(self, inputs, values):
        weights = dict(zip(self.origin, values, strict=True))
        return functional_call(self.base, (weights, self.buffers), (inputs,), strict=True)

    def terms(self, inputs, direction, *, last_only=False):
        def logits_at(values):
            logits = self.exact(inputs, values)
            return logits[:, -1] if last_only else logits

        return jvp(logits_at, (tuple(self.origin.values()),), (direction,))

    def predict(self, inputs, weights):
        # Only the direction depends on the virtual weights. Backpropagation
        # through this JVP gives the fixed Jacobian's transpose times d(loss)/d(logits).
        direction = tuple(weights[name] - ref for name, ref in self.origin.items())
        intercept, change = self.terms(inputs, direction)
        return intercept + change


def load_inputs(directory):
    report = read_json(directory / "report.json")
    datasets = read_json(directory / "datasets.json")
    lab_path = Path(__file__).resolve().with_name("finetuning-attribution.py")
    spec = importlib.util.spec_from_file_location("finetuning_attribution", lab_path)
    lab = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = lab
    spec.loader.exec_module(lab)
    require(report["schema"] == lab.SCHEMA and report["status"] == "passed" and report["run_mode"] == "full",
            "Expected a passed full fine-tuning attribution report")
    require(lab.source_metadata() == report["sources_sha256"], "Upstream sources differ from the accepted input report")
    require(lab.digest(report["design"]) == lab.digest(lab.design(SEEDS, lab.BASE_EPOCHS, lab.SFT_EPOCHS)),
            "Upstream design differs from the accepted protocol")
    data_identity = {**identity(directory / "datasets.json"), "records": len(datasets)}
    require(data_identity == report["raw_files"]["datasets.json"], "Upstream dataset file identity differs")
    require([item["seed"] for item in report["seeds"]] == [item["seed"] for item in datasets] == list(SEEDS),
            "Upstream seed order differs")
    inputs = {"id": "finetuning-attribution", "schema": lab.SCHEMA, "sources_sha256": report["sources_sha256"],
              "files": {"report.json": identity(directory / "report.json"), "datasets.json": data_identity}}
    return lab, inputs, report, datasets


def load_checkpoint(lab, directory, upstream, name):
    relative = lab.checkpoint_path(upstream["seed"], name)
    path = directory / relative
    record = upstream["checkpoints"][name]
    require(record["path"] == relative and identity(path) == {key: record[key] for key in ("bytes", "sha256")},
            f"Input checkpoint file identity differs for {relative}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    training = (upstream["base"] if name == "base" else upstream["cells"][name])["training"]
    require(len(state) == record["tensor_count"] and lab.state_sha(state) == record["state_sha256"] == training["state_sha256"],
            f"Input checkpoint tensor identity differs for {relative}")
    model = lab.text_training_core.make_model(0, lab.MODEL_CONFIG).eval()
    model.load_state_dict(state, strict=True)
    require(lab.state_sha(model.state_dict()) == record["state_sha256"], f"Strict loading changed {relative}")
    return model.requires_grad_(False), record


def centered(logits):
    return logits - logits.mean(dim=-1, keepdim=True)


def vector_norm(values):
    return float(torch.cat([value.detach().flatten().double() for value in values]).norm())


def revised_prefix(lab, prompts):
    return torch.tensor([[lab.TOKEN[token] for token in (*prompt.tokens, lab.PROTOCOLS["revised"][0])]
                         for prompt in prompts], dtype=torch.long)


def displacement_metrics(actual, prediction):
    residual = actual - prediction
    norm = float(actual.norm())
    require(norm > 0, "The centered logit change used as the denominator must be nonzero")
    return {"n": len(actual), "observed_l2": norm, "tangent_l2": float(prediction.norm()),
            "residual_l2": float(residual.norm()), "relative_l2_error": float(residual.norm()) / norm,
            "max_absolute_error": float(residual.abs().max())}


@torch.no_grad()
def displacement_curve(lab, seed, base, endpoint, probes):
    linearization = DecoderLinearization(deepcopy(base).double())
    values = tuple(linearization.origin.values())
    original_norm = vector_norm(values)
    endpoint_weights = dict(endpoint.named_parameters())
    delta = tuple(endpoint_weights[name].double() - weight for name, weight in linearization.origin.items())
    head_delta = tuple(change if name == HEAD else torch.zeros_like(change)
                       for name, change in zip(linearization.origin, delta, strict=True))
    prompts = [prompt for split in CURVE_SPLITS for prompt in probes[split]]
    inputs = revised_prefix(lab, prompts)
    first_count = len(probes[CURVE_SPLITS[0]])
    groups = {"all": slice(None), CURVE_SPLITS[0]: slice(first_count), CURVE_SPLITS[1]: slice(first_count, None)}
    split_names = [split for split in CURVE_SPLITS for _ in probes[split]]
    rows, summary = [], {}
    for name, direction in (("all_parameters", delta), ("head_only", head_delta)):
        original_logits, tangent_change = linearization.terms(inputs, direction, last_only=True)
        tangent_change = centered(tangent_change)
        direction_norm = vector_norm(direction)
        actual_changes, points = [], []
        for fraction in FRACTIONS:
            updated = tuple(weight + fraction * change for weight, change in zip(values, direction, strict=True))
            actual = centered(linearization.exact(inputs, updated)[:, -1] - original_logits)
            approx = fraction * tangent_change
            actual_changes.append(actual.tolist())
            metrics = {group: displacement_metrics(actual[positions], approx[positions])
                       for group, positions in groups.items()}
            points.append({"fraction": fraction, "relative_parameter_distance": fraction * direction_norm / original_norm,
                           "splits": metrics})
            if name == "head_only":
                require(metrics["all"]["max_absolute_error"] < 1e-10, "Frozen-feature head interpolation is not affine")
        summary[name] = points
        for index, (split, prompt) in enumerate(zip(split_names, prompts, strict=True)):
            rows.append({"seed": seed, "direction": name, "split": split, "probe_id": prompt.id,
                         "centered_logit_derivative": tangent_change[index].tolist(),
                         "centered_logit_changes": [{"fraction": fraction, "values": changes[index]}
                                                   for fraction, changes in zip(FRACTIONS, actual_changes, strict=True)]})
    return summary, rows


def fit(lab, model, weights, dataset, schedule, milestones):
    trainable = tuple(value for value in weights.values() if value.requires_grad)
    optimizer = torch.optim.AdamW(trainable, lr=lab.SFT_LR, betas=(0.9, 0.999), eps=1e-8,
                                  weight_decay=lab.WEIGHT_DECAY, foreach=False)
    inputs, labels = dataset
    trace, batch_losses = [], []

    @torch.no_grad()
    def assess(update):
        trace.append({"update": update, "ce": float(lab.cross_entropy(model, inputs, labels))})

    assess(0)
    for update, order in enumerate(schedule, start=1):
        optimizer.zero_grad(set_to_none=True)
        loss = lab.cross_entropy(model, inputs[order], labels[order])
        loss.backward()
        if update == 1:
            first_gradients = tuple(weight.grad.detach().clone() for weight in trainable)
        optimizer.step()
        batch_losses.append(float(loss.detach()))
        if update in milestones:
            assess(update)
    return trace, batch_losses, first_gradients, sum(weight.numel() for weight in trainable)


def save_or_verify_state(lab, directory, relative, state, snapshots, verify):
    path = directory / relative
    metadata = {"state_sha256": lab.state_sha(state), "tensor_count": len(state)}
    if verify:
        stored = torch.load(path, map_location="cpu", weights_only=True)
        require({**identity(path), **metadata} == snapshots[relative] and len(stored) == len(state)
                and lab.state_sha(stored) == metadata["state_sha256"], f"Replayed checkpoint differs for {relative}")
    else:
        with path.open("xb") as output:
            torch.save(state, output)
        snapshots[relative] = {**identity(path), **metadata}
    return metadata["state_sha256"]


@torch.no_grad()
def evaluate(lab, seed, arm, model, probes, data):
    rows, summary = [], {}
    for split in EVALUATION_SPLITS:
        prompts = probes[split]
        greedy = lab.generate(model, prompts)
        forced = model(revised_prefix(lab, prompts))[:, -1].argmax(dim=-1).tolist()
        block = []
        for prompt, output, first in zip(prompts, greedy, forced, strict=True):
            legacy = lab.target_codes(prompt, data["legacy_facts"])
            revised = lab.target_codes(prompt, data["revised_facts"])
            forced_token = lab.VOCAB[first]
            scores = lab.score(output, legacy, revised)
            block.append({"seed": seed, "arm": arm, "split": split, "probe_id": prompt.id,
                          "expected_output": list(lab.completion(revised, "revised")), "output": output,
                          "forced_first_token": forced_token,
                          "scores": {"forced_first_code": forced_token == revised[0], "content": scores["revised_content"],
                                     "format": scores["revised_format"], "exact": scores["exact_C1F1"]}})
        summary[split] = {"n": len(block)}
        for score in SCORES:
            correct = sum(row["scores"][score] for row in block)
            summary[split][score] = {"correct": correct, "rate": correct / len(block)}
        rows.extend(block)
    return summary, rows


def run_seed(lab, input_dir, upstream, data, directory, snapshots, verify):
    seed = data["seed"]
    _, sft, probes, _ = lab.verify_partitions(data)
    base, base_checkpoint = load_checkpoint(lab, input_dir, upstream, "base")
    endpoint, endpoint_checkpoint = load_checkpoint(lab, input_dir, upstream, "C1F1")
    require(all(torch.equal(value, dict(endpoint.named_buffers())[name]) for name, value in base.named_buffers()),
            "The base and adapted position buffers differ")
    dataset = lab.tensors(sft, data["revised_facts"], "revised", "completion")
    schedule = lab.batches(len(sft), lab.SFT_EPOCHS, data["data_seeds"]["sft_batches"])
    source_training = upstream["cells"]["C1F1"]["training"]
    lab.verify_training(source_training, dataset, schedule, lab.SFT_EPOCHS, base_checkpoint["state_sha256"])

    displacement, curves = displacement_curve(lab, seed, base, endpoint, probes)
    linearization = DecoderLinearization(base)
    head_only = deepcopy(base)
    head_only.head.requires_grad_(True)
    nonlinear = deepcopy(base).requires_grad_(True)
    virtual = {name: nn.Parameter(value.clone()) for name, value in linearization.origin.items()}
    models = {"base": base, "head_only": head_only, "tangent": partial(linearization.predict, weights=virtual),
              "nonlinear": nonlinear}
    weights = {"head_only": dict(head_only.named_parameters()), "tangent": virtual,
               "nonlinear": dict(nonlinear.named_parameters())}
    milestones = (1, 8, 32, 96, len(schedule))
    batch_rows = [{"seed": seed, "update": i, "batch_prompt_ids": [sft[index].id for index in order], "batch_ce": {}}
                  for i, order in enumerate(schedule, start=1)]
    training, first_gradients = {}, {}
    for arm in TRAINED_ARMS:
        trace, batch_losses, first_gradients[arm], count = fit(lab, models[arm], weights[arm], dataset, schedule, milestones)
        for row, loss in zip(batch_rows, batch_losses, strict=True):
            row["batch_ce"][arm] = loss
        distance = vector_norm(weights[arm][name].detach().double() - value.double()
                               for name, value in linearization.origin.items())
        if arm == "tangent":
            # These named tensors parameterize the affine predictor, not a nonlinear decoder checkpoint.
            state = {**{name: value.detach() for name, value in virtual.items()}, **linearization.buffers}
        else:
            state = models[arm].state_dict()
        relative = f"checkpoints/seed-{seed}-{arm}.pt"
        state_sha = save_or_verify_state(lab, directory, relative, state, snapshots, verify)
        training[arm] = {"trainable_parameters": count, "trace": trace, "checkpoint_path": relative,
                         "checkpoint_state_sha256": state_sha,
                         "relative_parameter_distance": distance / vector_norm(linearization.origin.values())}

    tangent_gradient, nonlinear_gradient = first_gradients["tangent"], first_gradients["nonlinear"]
    gradient_error = vector_norm(a - b for a, b in zip(tangent_gradient, nonlinear_gradient, strict=True))
    relative_gradient_error = gradient_error / vector_norm(nonlinear_gradient)
    first_losses = batch_rows[0]["batch_ce"]
    require(relative_gradient_error < 1e-5 and abs(first_losses["tangent"] - first_losses["nonlinear"]) < 1e-6,
            "Tangent and nonlinear arms disagree on the first minibatch at the shared base")
    require(lab.state_sha(base.state_dict()) == base_checkpoint["state_sha256"], "The Jacobian anchor moved")
    require(all(torch.equal(value, weights["head_only"][name]) for name, value in linearization.origin.items() if name != HEAD),
            "Head-only training modified a frozen feature parameter")

    evaluation, predictions = {}, []
    for arm, model in models.items():
        evaluation[arm], records = evaluate(lab, seed, arm, model, probes, data)
        predictions.extend(records)
    budget = {key: source_training[key] for key in ("examples", "epochs", "updates", "supervised_tokens",
                                                    "data_sha256", "schedule_sha256")}
    report = {"seed": seed, "source_checkpoints": {"base": base_checkpoint, "C1F1": endpoint_checkpoint},
              "training": {**budget, "first_gradient_relative_l2_error": relative_gradient_error, "arms": training},
              "displacement": displacement, "evaluation": evaluation}
    return report, {"displacement.jsonl": curves, "training.jsonl": batch_rows, "evaluation.jsonl": predictions}


def design(lab, upstream):
    return {
        "model": lab.MODEL_CONFIG, "vocabulary": list(lab.VOCAB), "parameter_count": upstream["parameter_count"],
        "attention_backend": "PyTorch scaled dot-product attention math backend",
        "optimizer": {"name": "AdamW", "lr": lab.SFT_LR, "weight_decay": lab.WEIGHT_DECAY,
                      "betas": [0.9, 0.999], "eps": 1e-8, "foreach": False},
        "batch_size": lab.BATCH_SIZE,
        "training_objective": "Mean next-token CE over all five revised completion tokens under teacher forcing.",
        "arms": {
            "base": "Frozen base decoder before the three fits.",
            "head_only": "Train the final linear vocabulary head while keeping hidden states at their base values.",
            "tangent": "Use base logits plus a Jacobian-vector product at the fixed base, for each input prefix. "
                       "AdamW acts on virtual absolute weights initialized at the base, so weight decay has the same origin as in the nonlinear arm.",
            "nonlinear": "Train the whole decoder and recalculate the forward and backward at the current weights.",
        },
        "displacement": {
            "dtype": "float64", "endpoint": "upstream C1F1 full SFT checkpoint", "fractions": list(FRACTIONS),
            "splits": list(CURVE_SPLITS), "prefix_token": lab.PROTOCOLS["revised"][0],
            "readout": "Next-token logits over the full vocabulary after the fixed revised answer prefix. Center across the vocabulary for each prompt.",
            "relative_error": "L2 norm over all selected prompts and vocabulary entries of observed change minus t J_0 delta, divided by L2 norm of observed change.",
            "head_control": "Restrict the same checkpoint displacement to the output head, retaining all other base weights.",
        },
        "evaluation": {
            "splits": list(EVALUATION_SPLITS), "generation_limit": lab.OUTPUT_TOKENS,
            "decoding": "Unmasked greedy from the prompt, stopping at EOS or the token limit.",
            "forced_first_code": "First new label is the top token in the whole vocabulary after the supplied revised answer prefix.",
            "content": "All code tokens extracted from free generation match the desired labels in order.",
            "format": "Free generation has the right wrappers, legal slots, singleton sentinel when applicable and final EOS.",
            "exact": "Free generation gets both content and format right.",
        },
    }


def run(input_dir, directory, saved):
    verify = saved is not None
    snapshots = saved["snapshots"] if verify else {}
    if verify:
        expected = {f"checkpoints/seed-{seed}-{arm}.pt" for seed in SEEDS for arm in TRAINED_ARMS}
        require(set(snapshots) == expected, "Unexpected fitted checkpoint set")
    else:
        (directory / "checkpoints").mkdir(parents=True, exist_ok=False)
    lab, inputs, upstream, datasets = load_inputs(input_dir)
    seeds = []
    streams = {name: [] for name in ("displacement.jsonl", "training.jsonl", "evaluation.jsonl")}
    for source_seed, dataset in zip(upstream["seeds"], datasets, strict=True):
        result, records = run_seed(lab, input_dir, source_seed, dataset, directory, snapshots, verify)
        seeds.append(result)
        for stream, rows in records.items():
            streams[stream].extend(rows)
        print(f"Seed {result['seed']} {'replayed' if verify else 'measured'}", flush=True)
    evaluation = {arm: {split: {score: lab.mean([seed["evaluation"][arm][split][score]["rate"] for seed in seeds])
                                for score in SCORES} for split in EVALUATION_SPLITS} for arm in ARMS}
    report = {"schema": SCHEMA, "status": "passed", "runtime": learning_core.environment_metadata(),
              "inputs": inputs, "design": design(lab, upstream), "seeds": seeds, "mean_evaluation": evaluation}
    return report, streams, snapshots


def main():
    args = parse_cli(__doc__, input_dir=True)
    learning_core.configure_cpu(1)
    directory = args.verify or args.out_dir
    saved = read_json(directory / "report.json") if args.verify else None
    if args.out_dir:
        directory.mkdir(parents=True, exist_ok=False)
    with sdpa_kernel(SDPBackend.MATH):
        report, streams, snapshots = run(args.input_dir, directory, saved)
    if args.verify:
        verify_evidence(directory, saved, report, streams)
        print(f"Verified {directory} from upstream checkpoints and replayed training")
    else:
        save_evidence(directory, report, streams, snapshots)
        print(f"Saved {directory}")


if __name__ == "__main__":
    main()
