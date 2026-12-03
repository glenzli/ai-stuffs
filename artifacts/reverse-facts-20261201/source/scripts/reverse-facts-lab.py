"""Measure forward recall, direct reverse generation, and candidate ranking on synthetic facts."""

from copy import deepcopy
from io import BytesIO
import math
import random

import torch
from torch.nn import functional as F

from learning_core import IGNORE_INDEX, configure_cpu, environment_metadata
from mechanism_lab import identity, parse_cli, read_json, require, save_evidence, verify_evidence
from text_training_core import make_model


SCHEMA = "reverse-facts-v1"
SEEDS = (11, 29, 47)
ARMS = ("base", "forward_only", "bidirectional")
TEMPLATES = {"forward": ("lookup-code", "which-code"), "reverse": ("lookup-name", "which-name")}
ENTITIES = tuple(f"name-{i:02}" for i in range(24))
CODES = tuple(f"code-{i:02}" for i in range(24))
VOCAB = ("<PAD>", "<BOS>", "<EOS>", *TEMPLATES["forward"], *TEMPLATES["reverse"], *ENTITIES, *CODES)
ID = {token: index for index, token in enumerate(VOCAB)}
BATCH_SIZE = 24
BASE_EPOCHS, SFT_EPOCHS = 144, 144
BASE_LR, SFT_LR, WEIGHT_DECAY = 0.003, 0.002, 0.01
CONFIG = {"vocab_size": len(VOCAB), "width": 48, "depth": 2, "heads": 4, "context": 12}


def maps(seed):
    rng = random.Random(seed + 2000)
    old_codes = rng.sample(CODES, len(CODES))
    new_codes = rng.sample(CODES, len(CODES))
    while any(old == new for old, new in zip(old_codes, new_codes, strict=True)):
        new_codes = rng.sample(CODES, len(CODES))
    return dict(zip(ENTITIES, old_codes, strict=True)), dict(zip(ENTITIES, new_codes, strict=True))


def question(template, subject):
    return ("<BOS>", template, subject)


def examples(mapping, arm):
    rows = []
    for name, code in mapping.items():
        forward = [(question(template, name), code) for template in TEMPLATES["forward"]]
        reverse = [(question(template, code), name) for template in TEMPLATES["reverse"]]
        if arm == "base":
            rows.extend(forward + reverse)
        elif arm == "forward_only":
            rows.extend((forward[0], forward[0]))
        else:
            rows.extend((forward[0], reverse[0]))
    return rows


def batch_tokens(prompts):
    return torch.tensor([[ID[token] for token in prompt] for prompt in prompts], dtype=torch.long)


def supervision(rows):
    tokens = batch_tokens([(*prompt, answer, "<EOS>") for prompt, answer in rows])
    inputs, labels = tokens[:, :-1].contiguous(), tokens[:, 1:].clone()
    labels[:, :-2] = IGNORE_INDEX
    return inputs, labels


def loss(model, inputs, labels):
    logits = model(inputs)
    return F.cross_entropy(logits.flatten(0, 1), labels.flatten(), ignore_index=IGNORE_INDEX)


def budget(rows, arm, seed):
    epochs, lr = (BASE_EPOCHS, BASE_LR) if arm == "base" else (SFT_EPOCHS, SFT_LR)
    examples = len(rows)
    require(examples % BATCH_SIZE == 0, "Training batches must be equal in size")
    return {"examples": examples, "epochs": epochs, "updates": epochs * examples // BATCH_SIZE,
            "supervised_tokens": epochs * examples * 2, "learning_rate": lr,
            "schedule_seed": seed + (3000 if arm == "base" else 4000)}


def train(model, inputs, labels, settings):
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"], weight_decay=WEIGHT_DECAY, foreach=False)
    rng = random.Random(settings["schedule_seed"])
    order = list(range(len(inputs)))
    model.train()
    for _ in range(settings["epochs"]):
        rng.shuffle(order)
        for offset in range(0, len(order), BATCH_SIZE):
            indices = order[offset:offset + BATCH_SIZE]
            optimizer.zero_grad(set_to_none=True)
            loss(model, inputs[indices], labels[indices]).backward()
            optimizer.step()
    model.eval()


@torch.no_grad()
def read_loss(model, inputs, labels):
    return float(loss(model, inputs, labels))


@torch.no_grad()
def readout(model, prompts):
    inputs = batch_tokens(prompts)
    logits = model(inputs)[:, -1]
    answer_ids = logits.argmax(dim=-1)
    next_ids = model(torch.cat((inputs, answer_ids[:, None]), dim=1))[:, -1].argmax(dim=-1)
    outputs = [[VOCAB[first]] if first == ID["<EOS>"] else [VOCAB[first], VOCAB[second]]
               for first, second in zip(answer_ids.tolist(), next_ids.tolist(), strict=True)]
    return outputs, logits.double().log_softmax(dim=-1)


def score(actual, expected):
    return {"label": actual[0] == expected, "exact": actual == [expected, "<EOS>"]}


def observations(seed, arm, model, old, new):
    rows = []
    old_inverse = {code: name for name, code in old.items()}
    new_inverse = {code: name for name, code in new.items()}
    for variant, (forward_template, reverse_template) in enumerate(zip(TEMPLATES["forward"], TEMPLATES["reverse"], strict=True)):
        forward = [question(forward_template, name) for name in ENTITIES]
        reverse = [question(reverse_template, code) for code in CODES]
        outputs, forward_logprobs = readout(model, forward)
        reverse_outputs, _ = readout(model, reverse)
        for name, forward_prompt, output in zip(ENTITIES, forward, outputs, strict=True):
            rows.append({"seed": seed, "arm": arm, "variant": variant, "direction": "forward", "prompt": list(forward_prompt),
                         "old": old[name], "new": new[name], "output": output, "scores_old": score(output, old[name]),
                         "scores_new": score(output, new[name])})
        for code, reverse_prompt, output in zip(CODES, reverse, reverse_outputs, strict=True):
            values = forward_logprobs[:, ID[code]].tolist()
            order = sorted(range(len(ENTITIES)), key=lambda index: (-values[index], index))
            ranking = [ENTITIES[index] for index in order]
            rows.append({"seed": seed, "arm": arm, "variant": variant, "direction": "reverse", "prompt": list(reverse_prompt),
                         "old": old_inverse[code], "new": new_inverse[code], "output": output,
                         "scores_old": score(output, old_inverse[code]), "scores_new": score(output, new_inverse[code]),
                         "rank_old": ranking.index(old_inverse[code]) + 1, "rank_new": ranking.index(new_inverse[code]) + 1,
                         "top_candidate": ranking[0], "candidate_logprobs": {name: values[index] for index, name in enumerate(ENTITIES)}})
    return rows


def summarize(rows):
    result = {}
    for arm in ARMS:
        result[arm] = {}
        for variant, group_name in enumerate(("primary", "paraphrase")):
            groups = {}
            for direction in TEMPLATES:
                group = [row for row in rows if row["arm"] == arm and row["variant"] == variant and row["direction"] == direction]
                counts = {"n": len(group)}
                for reference in ("old", "new"):
                    counts[reference] = {key: sum(row[f"scores_{reference}"][key] for row in group) for key in ("label", "exact")}
                    if direction == "reverse":
                        ranks = [row[f"rank_{reference}"] for row in group]
                        counts[reference].update(top1=sum(rank == 1 for rank in ranks),
                                                 mean_reciprocal_rank=sum(1 / rank for rank in ranks) / len(ranks))
                groups[direction] = counts
            result[arm][group_name] = groups
    return result


def design():
    return {"seeds": list(SEEDS), "arms": list(ARMS), "vocabulary": list(VOCAB), "model": CONFIG,
            "entities": list(ENTITIES), "codes": list(CODES), "templates": {key: list(value) for key, value in TEMPLATES.items()},
            "batch_size": BATCH_SIZE, "weight_decay": WEIGHT_DECAY,
            "supervision": "Next-token loss only on label and EOS. Both SFT arms restart AdamW and train the same number of steps.",
            "base_data": "Old one-to-one assignment, two templates per direction on each pair.",
            "new_data": "Disjoint assignments per entity. Each arm uses two primary-template records per pair.",
            "direct": "Unmasked greedy label and EOS within a two-token budget.",
            "ranking": "For each code, rank all entity candidates by its normalized next-token log probability in the forward prompt."}


def checkpoint_name(seed, arm):
    return f"checkpoints/seed-{seed}-{arm}.pt"


def measure(directory, saved=None):
    results, evidence, datasets = [], [], []
    snapshots = {} if saved is None else saved["snapshots"]
    names = {checkpoint_name(seed, arm) for seed in SEEDS for arm in ARMS}
    if saved is not None:
        require(set(snapshots) == names, "Unexpected reverse-facts checkpoint set")
        saved_training = [record["training"] for record in saved["seeds"]]
        require(len(saved_training) == len(SEEDS), "Unexpected training rows")
    for index, seed in enumerate(SEEDS):
        old, new = maps(seed)
        records = {arm: examples(old if arm == "base" else new, arm) for arm in ARMS}
        datasets.append({"seed": seed, "old": old, "new": new,
                         "examples": {arm: [{"prompt": list(prompt), "label": label} for prompt, label in rows]
                                      for arm, rows in records.items()}})
        models, training = {}, {}
        for arm in ARMS:
            relative = checkpoint_name(seed, arm)
            path = directory / relative
            inputs, labels = supervision(records[arm])
            settings = budget(records[arm], arm, seed)
            model = make_model(seed, CONFIG) if arm == "base" else deepcopy(models["base"])
            settings["ce_before"] = read_loss(model, inputs, labels)
            if saved is None:
                train(model, inputs, labels, settings)
                with path.open("xb") as file:
                    torch.save(model.state_dict(), file)
                snapshots[relative] = identity(path)
            else:
                require(identity(path) == snapshots[relative], f"Checkpoint identity differs for {relative}")
                model.load_state_dict(torch.load(BytesIO(path.read_bytes()), weights_only=True, map_location="cpu"), strict=True)
                model.eval()
            settings["ce_after"] = read_loss(model, inputs, labels)
            if saved is not None:
                from_snapshot = saved_training[index][arm]
                for key in ("ce_before", "ce_after"):
                    require(math.isclose(settings[key], from_snapshot[key], abs_tol=1e-7, rel_tol=1e-7),
                            f"Checkpoint loss differs for {relative}, {key}")
                    settings[key] = from_snapshot[key]
            models[arm] = model
            training[arm] = settings

        matched_rows = [training[arm] for arm in ARMS[1:]]
        for key in ("updates", "examples", "learning_rate", "epochs", "supervised_tokens", "schedule_seed"):
            require(matched_rows[0][key] == matched_rows[1][key], f"SFT budget differs on {key}")
        seed_rows = [row for arm, model in models.items()
                     for row in observations(seed, arm, model.double(), old, new)]
        evidence.extend(seed_rows)
        results.append({"seed": seed, "training": training, "results": summarize(seed_rows)})

    report = {"schema": SCHEMA, "status": "passed",
              "runtime": {**environment_metadata(), "dtype": "float32 train / float64 eval"},
              "design": design(), "seeds": results, "aggregate": summarize(evidence)}
    return report, {"evaluation.jsonl": evidence, "datasets.jsonl": datasets}, snapshots


if __name__ == "__main__":
    args = parse_cli(__doc__)
    configure_cpu(1)
    if args.verify:
        saved = read_json(args.verify / "report.json")
        report, streams, _ = measure(args.verify, saved)
        verify_evidence(args.verify, saved, report, streams)
        print(f"Verified {args.verify} from frozen checkpoints")
    else:
        args.out_dir.mkdir(parents=True, exist_ok=False)
        (args.out_dir / "checkpoints").mkdir()
        report, streams, snapshots = measure(args.out_dir)
        save_evidence(args.out_dir, report, streams, snapshots)
        print(f"Wrote {args.out_dir}")
