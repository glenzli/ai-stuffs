"""Run a controlled CPU fine-tuning and attribution lab on synthetic facts."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random

import torch
from torch.nn import functional as F

import learning_core
import text_training_core


SCHEMA = "finetuning-attribution-v1"
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SEEDS = (11, 29, 47)
BASE_EPOCHS, SFT_EPOCHS, BATCH_SIZE = 72, 48, 24
BASE_LR, SFT_LR, WEIGHT_DECAY = 0.003, 0.002, 0.01
REPLACEMENTS, RANDOM_DRAWS = 16, 3
EXAMPLES_PER_SPLIT = 3
ENTITIES = tuple(f"item-{index:02}" for index in range(24))
CODES = ("amber", "azure", "coral", "jade", "lilac", "onyx", "pearl", "teal")
TEMPLATES = {
    "which_seal": ("which", "seal", "has", "{a}", "reply"),
    "lookup_seal": ("lookup", "seal", "for", "{a}", "reply"),
    "identify_badge": ("identify", "badge", "of", "{a}", "reply"),
    "find_mark": ("find", "mark", "of", "{a}", "reply"),
    "ordered_pair": ("list", "{a}", "then", "{b}", "reply"),
}
PROTOCOLS = {"legacy": ("line", "end-line"), "revised": ("record", "end-record")}
VOCAB = ("<PAD>", "<BOS>", "<EOS>", "empty", *ENTITIES, *CODES,
         *sorted({token for template in TEMPLATES.values() for token in template if not token.startswith("{")}),
         *(token for markers in PROTOCOLS.values() for token in markers))
TOKEN = {label: index for index, label in enumerate(VOCAB)}
MODEL_CONFIG = {"vocab_size": len(VOCAB), "width": 48, "depth": 2, "heads": 4, "context": 16}
CELLS = {"C0F0": ("legacy", "legacy"), "C0F1": ("legacy", "revised"),
         "C1F0": ("revised", "legacy"), "C1F1": ("revised", "revised")}
SINGLETON_TEMPLATES = ("which_seal", "lookup_seal")
OUTPUT_TOKENS, PROMPT_TOKENS = 5, 6
CODE_POSITION = PROMPT_TOKENS
SCORES = ("legacy_content", "revised_content", "legacy_format", "revised_format",
          "exact_C0F0", "exact_C0F1", "exact_C1F0", "exact_C1F1")
PATCH_VARIANTS = ("recipient", "donor", "last_block", "first_block", "identity", "other_entity", "earlier_position")
RANDOM_ARMS = tuple(f"replacement_random_{draw}" for draw in range(1, RANDOM_DRAWS + 1))
SAVED_CHECKPOINTS = ("base", "C0F1", "C1F1")


@dataclass(frozen=True)
class Prompt:
    template: str
    entities: tuple[str, ...]

    @property
    def id(self):
        return ":".join((self.template, *self.entities))

    @property
    def tokens(self):
        entities = dict(zip(("a", "b"), self.entities))
        return ("<BOS>", *(word.format_map(entities) for word in TEMPLATES[self.template]))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def dump(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(dump(value).encode()).hexdigest()


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def state_sha(state):
    sha = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        sha.update(dump([name, str(tensor.dtype), list(tensor.shape)]).encode())
        sha.update(tensor.detach().contiguous().numpy().tobytes())
    return sha.hexdigest()


def data_seeds(seed):
    return {name: seed + 100_000 * index for index, name in enumerate(
        ("legacy_facts", "pair_partition", "revised_facts", "dev_entities", "base_batches", "sft_batches", "random_replacement"),
        start=1)}


def fact_map(seed, legacy=None):
    values = list(CODES) * (len(ENTITIES) // len(CODES))
    rng = random.Random(seed)
    while True:
        rng.shuffle(values)
        facts = dict(zip(ENTITIES, values))
        if legacy is None:
            return facts
        if all(facts[entity] != legacy[entity] for entity in ENTITIES) and all(
                len({facts[entity] for entity in ENTITIES if legacy[entity] == code}) > 1 for code in CODES):
            return facts


def pair_prompts(order, offsets):
    return [Prompt("ordered_pair", (entity, order[(index + offset) % len(order)]))
            for index, entity in enumerate(order) for offset in offsets]


def partitions(seeds):
    order = list(ENTITIES)
    random.Random(seeds["pair_partition"]).shuffle(order)
    singletons = [Prompt(template, (entity,)) for template in SINGLETON_TEMPLATES for entity in ENTITIES]
    seen = pair_prompts(order, (1, 5))
    unseen = pair_prompts(order, (2, 7))
    paraphrase = [Prompt("identify_badge", (entity,)) for entity in ENTITIES]
    dev = [Prompt("find_mark", (entity,)) for entity in ENTITIES]
    dev_entities = frozenset(random.Random(seeds["dev_entities"]).sample(ENTITIES, 12))
    probe_splits = {"recall": singletons[:len(ENTITIES)], "paraphrase": paraphrase,
                    "seen_pair": seen, "unseen_pair": unseen}
    return singletons + seen + paraphrase + dev, singletons + seen, probe_splits, [
        prompt for prompt in dev if prompt.entities[0] in dev_entities]


def completion(codes, protocol):
    prefix, suffix = PROTOCOLS[protocol]
    payload = tuple(codes) + (("empty",) if len(codes) == 1 else ())
    return (prefix, *payload, suffix, "<EOS>")


def target_codes(prompt, facts):
    return tuple(facts[entity] for entity in prompt.entities)


def tensors(prompts, facts, protocol, objective, *, replaced=(), legacy=None):
    rows = [prompt.tokens + completion(target_codes(prompt, legacy if prompt.id in replaced else facts), protocol)
            for prompt in prompts]
    tokens = torch.tensor([[TOKEN[token] for token in row] for row in rows], dtype=torch.long)
    inputs, labels = tokens[:, :-1].contiguous(), tokens[:, 1:].contiguous().clone()
    if objective == "completion":
        labels[:, :PROMPT_TOKENS - 1] = learning_core.IGNORE_INDEX
    if objective == "first_code":
        labels[:, :CODE_POSITION] = learning_core.IGNORE_INDEX
        labels[:, CODE_POSITION + 1:] = learning_core.IGNORE_INDEX
    return inputs, labels


def batches(size, epochs, seed):
    require(size % BATCH_SIZE == 0, "Full shuffled epochs require equal-sized batches")
    rng = random.Random(seed)
    result = []
    for _ in range(epochs):
        order = list(range(size))
        rng.shuffle(order)
        result.extend(order[i:i + BATCH_SIZE] for i in range(0, size, BATCH_SIZE))
    return result


def cross_entropy(model, inputs, labels):
    logits = model(inputs)
    return F.cross_entropy(logits.flatten(0, 1), labels.flatten(), ignore_index=learning_core.IGNORE_INDEX)


def train(model, dataset, schedule, epochs, lr):
    inputs, labels = dataset
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY, foreach=False)
    initial = state_sha(model.state_dict())
    model.train()
    with torch.no_grad():
        before = float(cross_entropy(model, inputs, labels))
    for order in schedule:
        optimizer.zero_grad(set_to_none=True)
        cross_entropy(model, inputs[order], labels[order]).backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        after = float(cross_entropy(model, inputs, labels))
    return {"initial_state_sha256": initial, "state_sha256": state_sha(model.state_dict()),
            "data_sha256": digest([inputs.tolist(), labels.tolist()]),
            "schedule_sha256": digest(schedule), "examples": len(inputs), "epochs": epochs, "updates": len(schedule),
            "example_presentations": len(schedule) * BATCH_SIZE, "input_tokens": inputs.numel() * epochs,
            "supervised_tokens": int((labels != learning_core.IGNORE_INDEX).sum()) * epochs,
            "train_ce_before": before, "train_ce_after": after}


@torch.no_grad()
def generate(model, prompts):
    inputs = torch.tensor([[TOKEN[token] for token in prompt.tokens] for prompt in prompts], dtype=torch.long)
    continuation = [[] for _ in prompts]
    done = torch.zeros(len(prompts), dtype=torch.bool)
    for _ in range(OUTPUT_TOKENS):
        next_token = model(inputs)[:, -1].argmax(dim=-1)
        for index, token in enumerate(next_token.tolist()):
            if not done[index]:
                continuation[index].append(VOCAB[token])
        inputs = torch.cat((inputs, next_token.masked_fill(done, TOKEN["<PAD>"])[:, None]), dim=1)
        done |= next_token == TOKEN["<EOS>"]
        if bool(done.all()):
            break
    return continuation


def score(output, legacy, revised):
    payload = tuple(word for word in output if word in CODES)
    result = {"legacy_content": payload == tuple(legacy), "revised_content": payload == tuple(revised)}
    for name, (prefix, suffix) in PROTOCOLS.items():
        result[f"{name}_format"] = (len(output) == OUTPUT_TOKENS and output[0] == prefix and output[1] in CODES
                                    and (output[2] == "empty" if len(legacy) == 1 else output[2] in CODES)
                                    and output[3] == suffix and output[4] == "<EOS>")
    result.update({f"exact_{cell}": result[f"{content}_content"] and result[f"{format_name}_format"]
                   for cell, (content, format_name) in CELLS.items()})
    return result


def summarize(rows):
    row_count = len(rows)
    result = {"n": row_count}
    for key in SCORES:
        correct = sum(row["scores"][key] for row in rows)
        result[key] = {"correct": correct, "rate": correct / row_count}
    result["examples"] = [{"probe_id": row["probe_id"], "output": row["output"]} for row in rows[:EXAMPLES_PER_SPLIT]]
    return result


def evaluation_summaries(splits, dev_entities, raw, prompt_entities):
    groups = defaultdict(list)
    for row in raw:
        groups[row["split"]].append(row)
        if row["split"] == "paraphrase" and prompt_entities[row["probe_id"]][0] in dev_entities:
            groups["attribution_target_paraphrase"].append(row)
    return {split: summarize(groups[split]) for split in (*splits, "attribution_target_paraphrase")}


def evaluate(seed, name, model, probes, legacy, revised, dev_entities):
    raw = []
    for split, prompts in probes.items():
        for prompt, output in zip(prompts, generate(model, prompts)):
            raw.append({"seed": seed, "checkpoint": name, "split": split, "probe_id": prompt.id, "output": output,
                        "scores": score(output, target_codes(prompt, legacy), target_codes(prompt, revised))})
    entities = {prompt.id: prompt.entities for prompts in probes.values() for prompt in prompts}
    return evaluation_summaries(probes, dev_entities, raw, entities), raw


def gradients(model, dataset):
    return torch.autograd.grad(cross_entropy(model, *dataset), tuple(model.parameters()))


def gradient_dot(left, right):
    return sum(float(a.flatten().double().dot(b.flatten().double())) for a, b in zip(left, right))


def difference(left, right):
    return tuple(a - b for a, b in zip(left, right))


def finite_difference(model, dataset, direction, expected):
    step = 1e-4 / math.sqrt(gradient_dot(direction, direction))
    losses = []
    for sign in (-1, 1):
        perturbed = deepcopy(model).double()
        with torch.no_grad():
            for parameter, tangent in zip(perturbed.parameters(), direction):
                parameter.add_(tangent.double(), alpha=sign * step)
            losses.append(float(cross_entropy(perturbed, *dataset)))
    observed = (losses[1] - losses[0]) / (2 * step)
    error = abs(observed - expected)
    tolerance = 2e-5 + 2e-4 * abs(expected)
    require(error <= tolerance, "Attribution directional derivative disagrees with finite difference")
    return {"expected": expected, "observed": observed, "absolute_error": error, "tolerance": tolerance, "step": step}


def ranked_examples(model, candidates, development, legacy, revised):
    dev_data = tensors(development, revised, "revised", "first_code")
    reference = gradients(model, dev_data)
    rows = []
    for prompt in candidates:
        current = gradients(model, tensors([prompt], revised, "revised", "completion"))
        replacement = gradients(model, tensors([prompt], legacy, "revised", "completion"))
        original_alignment = gradient_dot(reference, current)
        replacement_alignment = gradient_dot(reference, replacement)
        rows.append({"example_id": prompt.id, "template": prompt.template, "entity": prompt.entities[0],
                     "original_alignment": original_alignment, "replacement_alignment": replacement_alignment,
                     "score": original_alignment - replacement_alignment})
    rows.sort(key=lambda row: (-row["score"], row["example_id"]))
    first = next(prompt for prompt in candidates if prompt.id == rows[0]["example_id"])
    current = gradients(model, tensors([first], revised, "revised", "completion"))
    replacement = gradients(model, tensors([first], legacy, "revised", "completion"))
    audit = finite_difference(model, dev_data, difference(current, replacement), rows[0]["score"])
    return rows, {"example_id": first.id, **audit}


def selection_pattern(selection, candidates):
    selected = defaultdict(list)
    for prompt in candidates:
        if prompt.id in selection:
            selected[prompt.entities[0]].append(prompt.template)
    return [tuple(selected[entity]) for entity in ENTITIES]


def replacement_groups(ranking, candidates, seed):
    high = frozenset(row["example_id"] for row in ranking[:REPLACEMENTS])
    pattern = selection_pattern(high, candidates)
    result = {"replacement_high": high}
    rng = random.Random(seed)
    for name in RANDOM_ARMS:
        while True:
            rng.shuffle(pattern)
            templates = dict(zip(ENTITIES, pattern))
            selected = frozenset(prompt.id for prompt in candidates if prompt.template in templates[prompt.entities[0]])
            if selected not in result.values():
                result[name] = selected
                break
    return result


def forward_hooked(model, inputs, hook_factory, block_indexes):
    handles = [model.blocks[index].register_forward_hook(hook_factory(index)) for index in block_indexes]
    try:
        return model(inputs)[:, -1]
    finally:
        for handle in handles:
            handle.remove()


def capture(model, inputs):
    activations = {}

    def save(index):
        def hook(_module, _inputs, output):
            activations[index] = output[0].clone()
        return hook

    logits = forward_hooked(model, inputs, save, range(len(model.blocks)))
    return logits, activations


def patch(model, inputs, layer, position, source, order=slice(None)):
    def splice(_index):
        def hook(_module, _inputs, output):
            residual, cache = output
            changed = residual.clone()
            changed[:, position] = source[order, position]
            return changed, cache
        return hook

    return forward_hooked(model, inputs, splice, [layer])


def patch_summary(raw):
    margins = {name: sum(row["margins"][name] for row in raw) / len(raw) for name in PATCH_VARIANTS}
    return {"n": len(raw), "mean_margin": margins,
            "positive_margin": {name: sum(row["margins"][name] > 0 for row in raw) for name in PATCH_VARIANTS},
            "last_block_minus_recipient": margins["last_block"] - margins["recipient"],
            "first_block_minus_recipient": margins["first_block"] - margins["recipient"],
            "other_entity_minus_recipient": margins["other_entity"] - margins["recipient"]}


@torch.no_grad()
def activation_patch(seed, recipient, donor, prompts, legacy, revised):
    inputs = torch.tensor([[TOKEN[token] for token in (*prompt.tokens, PROTOCOLS["revised"][0])]
                           for prompt in prompts], dtype=torch.long)
    recipient_logits, recipient_states = capture(recipient, inputs)
    donor_logits, donor_states = capture(donor, inputs)
    last = len(recipient.blocks) - 1
    entity_position = prompts[0].tokens.index(prompts[0].entities[0])
    sorted_rows = sorted(range(len(prompts)), key=lambda i: revised[prompts[i].entities[0]])
    shift = len(prompts) // len(CODES)
    other = [0] * len(prompts)
    for idx, target in enumerate(sorted_rows):
        other[target] = sorted_rows[(idx + shift) % len(prompts)]
    require(all(revised[prompt.entities[0]] != revised[prompts[other[i]].entities[0]]
                for i, prompt in enumerate(prompts)), "Other-entity donor shares the target revised code")
    logits = {"recipient": recipient_logits, "donor": donor_logits,
              "last_block": patch(recipient, inputs, last, -1, donor_states[last]),
              "first_block": patch(recipient, inputs, 0, -1, donor_states[0]),
              "identity": patch(recipient, inputs, last, -1, recipient_states[last]),
              "other_entity": patch(recipient, inputs, last, -1, donor_states[last], other),
              "earlier_position": patch(recipient, inputs, last, entity_position, donor_states[last])}
    errors = {name: float((logits[name] - recipient_logits).abs().max()) for name in ("identity", "earlier_position")}
    require(max(errors.values()) <= 1e-6, "Activation patch identity or causal position control changed logits")
    raw = []
    for i, prompt in enumerate(prompts):
        old = TOKEN[legacy[prompt.entities[0]]]
        new = TOKEN[revised[prompt.entities[0]]]
        raw.append({"seed": seed, "probe_id": prompt.id, "other_entity_probe_id": prompts[other[i]].id,
                    "margins": {name: float(values[i, new] - values[i, old]) for name, values in logits.items()}})
    return {**patch_summary(raw), "control_max_logit_error": errors}, raw


def mean(values):
    return sum(values) / len(values)


def train_cell(base, ablation, sft, legacy, revised, schedule, epochs, replaced=()):
    contents, protocol = CELLS[ablation]
    mapping = legacy if contents == "legacy" else revised
    model = deepcopy(base)
    training = train(model, tensors(sft, mapping, protocol, "completion", replaced=replaced, legacy=legacy), schedule, epochs, SFT_LR)
    return model, training


def checkpoint_path(seed, name):
    return f"checkpoints/seed-{seed}-{name}.pt"


def save_checkpoint(directory, seed, name, model):
    relative = checkpoint_path(seed, name)
    path = directory / relative
    state = model.state_dict()
    torch.save(state, path)
    return {"path": relative, "bytes": path.stat().st_size, "sha256": file_sha(path),
            "state_sha256": state_sha(state), "tensor_count": len(state)}


def seed_run(seed, base_epochs, sft_epochs, directory):
    seeds = data_seeds(seed)
    base_prompts, sft, probes, development = partitions(seeds)
    legacy = fact_map(seeds["legacy_facts"])
    base = text_training_core.make_model(seed, MODEL_CONFIG)
    base_schedule = batches(len(base_prompts), base_epochs, seeds["base_batches"])
    base_training = train(base, tensors(base_prompts, legacy, "legacy", "full_sequence"), base_schedule, base_epochs, BASE_LR)

    # The new label mapping is first sampled after the legacy-only base is frozen.
    revised = fact_map(seeds["revised_facts"], legacy)
    dev_entities = {prompt.entities[0] for prompt in development}
    base_evaluation, raw = evaluate(seed, "base", base, probes, legacy, revised, dev_entities)
    sft_schedule = batches(len(sft), sft_epochs, seeds["sft_batches"])
    cells, models = {}, {}
    for cell in CELLS:
        models[cell], training = train_cell(base, cell, sft, legacy, revised, sft_schedule, sft_epochs)
        evaluation, rows = evaluate(seed, cell, models[cell], probes, legacy, revised, dev_entities)
        cells[cell] = {"training": training, "evaluation": evaluation}
        raw.extend(rows)

    candidates = [prompt for prompt in sft if prompt.template in SINGLETON_TEMPLATES]
    ranking, derivative = ranked_examples(base, candidates, development, legacy, revised)
    replacements = {}
    groups = replacement_groups(ranking, candidates, seeds["random_replacement"])
    for name, selected in groups.items():
        model, training = train_cell(base, "C1F1", sft, legacy, revised, sft_schedule, sft_epochs, selected)
        evaluation, rows = evaluate(seed, name, model, probes, legacy, revised, dev_entities)
        replacements[name] = {"replaced_example_ids": sorted(selected), "training": training, "evaluation": evaluation}
        raw.extend(rows)

    patch_report, patch_rows = activation_patch(seed, models["C0F1"], models["C1F1"], probes["paraphrase"], legacy, revised)
    checkpoints = {name: save_checkpoint(directory, seed, name, base if name == "base" else models[name])
                   for name in SAVED_CHECKPOINTS}
    result = {"seed": seed, "base": {"training": base_training, "evaluation": base_evaluation}, "cells": cells,
              "attribution": {"candidate_count": len(ranking), "finite_difference": derivative, "replacement_arms": replacements},
              "patch": patch_report, "checkpoints": checkpoints}
    all_prompts = base_prompts + probes["unseen_pair"]
    data = {"seed": seed, "data_seeds": seeds, "legacy_facts": legacy, "revised_facts": revised,
            "prompts": {prompt.id: {"template": prompt.template, "entities": prompt.entities, "tokens": prompt.tokens}
                        for prompt in all_prompts},
            "base_prompt_ids": [prompt.id for prompt in base_prompts], "sft_prompt_ids": [prompt.id for prompt in sft],
            "development_prompt_ids": [prompt.id for prompt in development],
            "evaluation_prompt_ids": {split: [prompt.id for prompt in prompts] for split, prompts in probes.items()}}
    return result, data, raw, [{"seed": seed, **row} for row in ranking], patch_rows


def metric(evaluation, split, score_name):
    return evaluation[split][score_name]["rate"]


def factorial(values):
    a, b, c, d = (values[name] for name in CELLS)
    return {"content_main_effect": ((c - a) + (d - b)) / 2,
            "format_main_effect": ((b - a) + (d - c)) / 2, "interaction": (d - c) - (b - a)}


def aggregate(results):
    splits = results[0]["base"]["evaluation"]
    rates = {}
    effects = {}
    for split in splits:
        rates[split] = {name: {score_name: mean([metric((row["base"] if name == "base" else row["cells"][name])["evaluation"], split, score_name)
                                               for row in results]) for score_name in SCORES} for name in ("base", *CELLS)}
        effects[split] = {score_name: factorial({name: rates[split][name][score_name] for name in CELLS})
                          for score_name in ("revised_content", "revised_format")}
    replacement = {}
    for split in splits:
        per_seed = []
        for row in results:
            arms = row["attribution"]["replacement_arms"]
            reference = metric(row["cells"]["C1F1"]["evaluation"], split, "revised_content")
            high = metric(arms["replacement_high"]["evaluation"], split, "revised_content")
            random_rates = [metric(arms[name]["evaluation"], split, "revised_content") for name in RANDOM_ARMS]
            per_seed.append({"seed": row["seed"], "reference": reference, "high": high, "random_rates": random_rates,
                             "high_minus_random_mean": high - mean(random_rates)})
        replacement[split] = {"seeds": per_seed, "mean_high_minus_random": mean([row["high_minus_random_mean"] for row in per_seed]),
                              "mean_high_minus_reference": mean([row["high"] - row["reference"] for row in per_seed])}
    patch_effects = {name: mean([row["patch"][name] for row in results]) for name in (
        "last_block_minus_recipient", "first_block_minus_recipient", "other_entity_minus_recipient")}
    return {"mean_rates": rates, "factorial_effects": effects, "replacement_revised_content": replacement,
            "patch_mean_margin_changes": patch_effects}


def design(seeds, base_epochs, sft_epochs):
    return {"seeds": list(seeds), "model": MODEL_CONFIG, "vocabulary": VOCAB, "templates": TEMPLATES, "protocols": PROTOCOLS,
            "optimizer": {"name": "AdamW", "base_lr": BASE_LR, "sft_lr": SFT_LR, "weight_decay": WEIGHT_DECAY},
            "budgets": {"base_epochs": base_epochs, "sft_epochs": sft_epochs, "batch_size": BATCH_SIZE,
                        "base_objective": "full next-token cross entropy", "sft_objective": "CE on five completion labels only"},
            "factors": {"cells": CELLS, "cell_order": list(CELLS),
                        "content": "C0 replays legacy labels. C1 uses a fresh balanced reassignment sampled after legacy-only base training. Each item changes code and every legacy code is split across multiple revised codes.",
                        "format": "F0 uses line and end-line. F1 uses record and end-record. Payload positions, empty singleton slot and EOS stay fixed."},
            "splits": {"recall": "which_seal prompts included in base and SFT", "paraphrase": "identify_badge prompts held out of SFT; present with legacy labels in the base",
                       "seen_pair": "SFT ordered_pairs using scan offsets 1 and 5 on a seed-shuffled entity ring",
                       "unseen_pair": "Offsets 2 and 7 on the same ring and the same pair template. Neither ordering of each test entity pair co-occurs in the base or SFT. Each component appeared alone and in both pair roles. Answer both lookup values in order.",
                       "attribution_target_paraphrase": "The final paraphrase rows for development entities. The separate find_mark development template is held out of SFT and final evaluation."},
            "metrics": {"decoding": "unmasked greedy, up to five output tokens, stop at EOS",
                        "content": "All recognized code tokens extracted in order and compared to the requested one or two fact values.",
                        "format": "Five tokens with the appropriate wrapper, valid code slots, singleton sentinel when needed, and EOS.",
                        "exact": "Joint content and format correctness for the named cell.",
                        "factorial": "Equal-seed mean accuracy. Main effects average the two paired simple effects. Interaction is the format effect under C1 minus the format effect under C0."},
            "attribution": {"cell": "C1F1", "checkpoint": "shared frozen base", "candidate_templates": SINGLETON_TEMPLATES,
                            "reference": "Mean first-code CE under a teacher-forced revised prefix for 12 development singleton prompts.",
                            "score": "dot(grad dev CE, grad revised example CE minus grad legacy-label replacement CE), using all parameters and mean completion CE per example. Positive scores estimate larger local loss increases under one infinitesimal SGD replacement, per unit step in the example gradient.",
                            "replacement": "Replace the code label in the 16 highest-scoring singleton records by that entity's legacy code, retain the revised wrappers, and retrain from the base. Three random controls permute the high selection's per-entity template patterns across entities, preserving records by template, modified code labels, and multiplicity of selection per entity.",
                            "random_draws": RANDOM_DRAWS, "replaced_records": REPLACEMENTS},
            "patch": {"recipient": "C0F1", "donor": "C1F1", "split": "paraphrase",
                      "site": "Post-block residual stream at the teacher-forced revised prefix token. Each feature is overwritten in the recipient by the same-prompt donor activation. Recipient suffix weights and output head run normally.",
                      "readout": "revised-code logit minus legacy-code logit for the next token",
                      "controls": "Recipient self patch; different-entity donor at the same site with a different revised target; final-block patch at the earlier entity position with no downstream mixing; first-block same-site patch."},
            "limits": ["Synthetic, balanced single-token facts and one shallow decoder. The pair task composes two independent lookups.",
                       "Held-out wording uses a template taught to the base. Recall uses prompts and labels shared by the relevant training cell.",
                       "Few seeds and matched random draws yield descriptive effects. Local SGD alignment is a ranking heuristic for a multi-step AdamW rerun.",
                       "Cross-checkpoint activation patching tests local sufficiency at a specified site and readout, with shared initial coordinates and changed downstream weights."]}


def source_metadata():
    sources = (Path(__file__).resolve(), ROOT / "scripts/text_training_core.py", ROOT / "scripts/learning_core.py",
               ROOT / "scripts/framework-requirements.txt")
    return {str(source.relative_to(ROOT)): file_sha(source) for source in sources}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def write_rows(path, rows):
    with path.open("w", encoding="utf-8") as output:
        for row in rows:
            output.write(dump(row) + "\n")


def file_metadata(path, records):
    return {"sha256": file_sha(path), "bytes": path.stat().st_size, "records": records}


def run(directory, smoke):
    learning_core.configure_cpu(1)
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "checkpoints").mkdir()
    seeds, base_epochs, sft_epochs = ((DEFAULT_SEEDS[0],), 2, 2) if smoke else (DEFAULT_SEEDS, BASE_EPOCHS, SFT_EPOCHS)
    results, datasets, evaluation, ranking, patch_rows = [], [], [], [], []
    for seed in seeds:
        print(f"seed={seed} starting", flush=True)
        result, data, eval_rows, rank_rows, patch = seed_run(seed, base_epochs, sft_epochs, directory)
        results.append(result)
        datasets.append(data)
        evaluation.extend(eval_rows)
        ranking.extend(rank_rows)
        patch_rows.extend(patch)
        print(f"seed={seed} finished", flush=True)
    write_json(directory / "datasets.json", datasets)
    raw = {"datasets.json": file_metadata(directory / "datasets.json", len(datasets))}
    for name, rows in (("evaluation.jsonl", evaluation), ("ranking.jsonl", ranking), ("patch.jsonl", patch_rows)):
        path = directory / name
        write_rows(path, rows)
        raw[name] = file_metadata(path, len(rows))
    report = {"schema": SCHEMA, "status": "passed", "run_mode": "smoke" if smoke else "full",
              "runtime": learning_core.environment_metadata(), "design": design(seeds, base_epochs, sft_epochs),
              "parameter_count": sum(parameter.numel() for parameter in text_training_core.make_model(0, MODEL_CONFIG).parameters()),
              "sources_sha256": source_metadata(), "raw_files": raw, "seeds": results, "aggregate": aggregate(results)}
    write_json(directory / "report.json", report)
    verify(directory)
    return report


def verify_partitions(data):
    seeds = data_seeds(data["seed"])
    base, sft, probes, development = partitions(seeds)
    legacy = fact_map(seeds["legacy_facts"])
    revised = fact_map(seeds["revised_facts"], legacy)
    require(data["data_seeds"] == seeds and data["legacy_facts"] == legacy and data["revised_facts"] == revised,
            "Stored facts or random seeds differ from the frozen design")
    prompt_data = {prompt.id: {"template": prompt.template, "entities": list(prompt.entities), "tokens": list(prompt.tokens)}
                   for prompt in base + probes["unseen_pair"]}
    require(data["prompts"] == prompt_data, "Stored prompts differ from the frozen design")
    require(data["base_prompt_ids"] == [prompt.id for prompt in base] and data["sft_prompt_ids"] == [prompt.id for prompt in sft]
            and data["development_prompt_ids"] == [prompt.id for prompt in development]
            and data["evaluation_prompt_ids"] == {name: [prompt.id for prompt in rows] for name, rows in probes.items()},
            "Stored split identities differ from the frozen design")
    sft_templates = {prompt.template for prompt in sft}
    sft_ids = {prompt.id for prompt in sft}
    eval_ids = {prompt.id for rows in probes.values() for prompt in rows}
    base_pairs = {frozenset(prompt.entities) for prompt in base if len(prompt.entities) == 2}
    require(not any(frozenset(prompt.entities) in base_pairs for prompt in probes["unseen_pair"]),
            "An unordered unseen pair appeared in base training")
    require(not any(prompt.template in sft_templates or prompt.id in eval_ids for prompt in development)
            and not any(prompt.template in sft_templates for prompt in probes["paraphrase"]),
            "A held-out template or development prompt leaked into the wrong split")
    require(all(prompt.id in sft_ids for prompt in probes["recall"] + probes["seen_pair"]), "Familiar prompts are absent from SFT")
    for role in range(2):
        require(Counter(prompt.entities[role] for prompt in probes["seen_pair"]) == Counter({entity: 2 for entity in ENTITIES})
                == Counter(prompt.entities[role] for prompt in probes["unseen_pair"]), "Pair role counts are imbalanced")
    require(Counter(legacy.values()) == Counter(revised.values()), "Legacy and revised code marginals differ")
    return base, sft, probes, development


def verify_training(training, dataset, schedule, epochs, initial):
    inputs, labels = dataset
    require(training["initial_state_sha256"] == initial and training["schedule_sha256"] == digest(schedule)
            and training["data_sha256"] == digest([inputs.tolist(), labels.tolist()]), "Checkpoint, schedule, or tensor data identity differs")
    actual = [training[name] for name in ("examples", "epochs", "updates", "example_presentations", "input_tokens", "supervised_tokens")]
    expected = [len(inputs), epochs, len(schedule), len(inputs) * epochs, inputs.numel() * epochs,
                int((labels != learning_core.IGNORE_INDEX).sum()) * epochs]
    require(actual == expected, "Training budget does not match the recorded examples")
    require(all(math.isfinite(training[key]) for key in ("train_ce_before", "train_ce_after")), "Nonfinite training loss")
    state_sha = training["state_sha256"]
    require(len(state_sha) == 64 and all(c in "0123456789abcdef" for c in state_sha), "Malformed model state digest")


def verify_evaluations(result, data, rows, development):
    legacy, revised = data["legacy_facts"], data["revised_facts"]
    splits = data["evaluation_prompt_ids"]
    entities = {key: value["entities"] for key, value in data["prompts"].items()}
    dev_entities = {prompt.entities[0] for prompt in development}
    checkpoints = {"base": result["base"], **result["cells"], **result["attribution"]["replacement_arms"]}
    require({row["checkpoint"] for row in rows} == set(checkpoints), "Raw evaluation checkpoints differ")
    for name, checkpoint in checkpoints.items():
        checkpoint_rows = [row for row in rows if row["checkpoint"] == name]
        actual = defaultdict(list)
        for row in checkpoint_rows:
            actual[row["split"]].append(row["probe_id"])
            output = row["output"]
            require(0 < len(output) <= OUTPUT_TOKENS and set(output) <= set(VOCAB)
                    and "<EOS>" not in output[:-1], "Malformed raw greedy continuation")
            prompt_entities = entities[row["probe_id"]]
            expected = score(output, [legacy[entity] for entity in prompt_entities], [revised[entity] for entity in prompt_entities])
            require(row["scores"] == expected, "Stored evaluation score does not match raw continuation")
        require(actual == splits, "Raw evaluation records do not match the declared probe order and counts")
        require(checkpoint["evaluation"] == evaluation_summaries(splits, dev_entities, checkpoint_rows, entities),
                "Checkpoint summary does not match the rescored evaluation rows")


def verify_ranking(result, candidates, ranking, random_seed):
    attribution = result["attribution"]
    require(len(ranking) == attribution["candidate_count"] == len(candidates)
            and {row["example_id"] for row in ranking} == {prompt.id for prompt in candidates}, "Ranking coverage differs")
    prompts = {prompt.id: prompt for prompt in candidates}
    for row in ranking:
        prompt = prompts[row["example_id"]]
        require(row["template"] == prompt.template and row["entity"] == prompt.entities[0]
                and row["score"] == row["original_alignment"] - row["replacement_alignment"], "Ranking row has inconsistent gradient score")
    require(ranking == sorted(ranking, key=lambda row: (-row["score"], row["example_id"])), "Ranking sort order differs")
    audit = attribution["finite_difference"]
    require(audit["example_id"] == ranking[0]["example_id"] and audit["expected"] == ranking[0]["score"]
            and audit["absolute_error"] == abs(audit["expected"] - audit["observed"]) <= audit["tolerance"],
            "Finite-difference control does not match the ranked example")
    groups = replacement_groups(ranking, candidates, random_seed)
    require(set(groups) == set(attribution["replacement_arms"]), "Replacement checkpoints differ")
    high_pattern = Counter(selection_pattern(groups["replacement_high"], candidates))
    for name, selection in groups.items():
        require(attribution["replacement_arms"][name]["replaced_example_ids"] == sorted(selection)
                and len(selection) == REPLACEMENTS and Counter(selection_pattern(selection, candidates)) == high_pattern,
                "Replacement selection does not match the ranking or the random-control constraints")
    return groups


def verify_checkpoints(directory, result):
    require(set(result["checkpoints"]) == set(SAVED_CHECKPOINTS), "Checkpoint snapshot coverage differs")
    models = {}
    for name in SAVED_CHECKPOINTS:
        relative = checkpoint_path(result["seed"], name)
        path = directory / relative
        entry = result["checkpoints"][name]
        require(entry["path"] == relative and entry["bytes"] == path.stat().st_size
                and entry["sha256"] == file_sha(path), f"Checkpoint file identity differs for {relative}")
        state = torch.load(path, map_location="cpu", weights_only=True)
        training = (result["base"] if name == "base" else result["cells"][name])["training"]
        require(state_sha(state) == entry["state_sha256"] == training["state_sha256"]
                and len(state) == entry["tensor_count"], f"Checkpoint tensor identity differs for {relative}")
        model = text_training_core.make_model(0, MODEL_CONFIG)
        model.load_state_dict(state, strict=True)
        models[name] = model.eval()
    return models


def verify_patch(result, data, rows, models, prompts):
    patch = result["patch"]
    expected = data["evaluation_prompt_ids"]["paraphrase"]
    require([row["probe_id"] for row in rows] == expected and sorted(row["other_entity_probe_id"] for row in rows) == sorted(expected),
            "Activation-patch probes or donor assignment differ")
    summary = patch_summary(rows)
    require({key: patch[key] for key in summary} == summary, "Activation-patch summary does not match raw margins")
    errors = patch["control_max_logit_error"]
    require(set(errors) == {"identity", "earlier_position"} and all(0 <= value <= 1e-6 for value in errors.values()), "Activation-patch control error exceeded tolerance")
    revised = data["revised_facts"]
    for row in rows:
        entity = data["prompts"][row["probe_id"]]["entities"][0]
        other_entity = data["prompts"][row["other_entity_probe_id"]]["entities"][0]
        margins = row["margins"]
        require(set(margins) == set(PATCH_VARIANTS) and revised[entity] != revised[other_entity]
                and all(abs(margins[key] - margins["recipient"]) <= 2e-6 for key in errors), "Unexpected control margin or donor entity")
    _, replay = activation_patch(result["seed"], models["C0F1"], models["C1F1"], prompts, data["legacy_facts"], revised)
    for saved, measured in zip(rows, replay):
        require(saved["probe_id"] == measured["probe_id"] and saved["other_entity_probe_id"] == measured["other_entity_probe_id"]
                and all(math.isclose(saved["margins"][name], measured["margins"][name], rel_tol=1e-6, abs_tol=1e-5)
                        for name in PATCH_VARIANTS), "Saved weights did not reproduce the activation-patch readout")


def verify(directory):
    learning_core.configure_cpu(1)
    report = json.loads((directory / "report.json").read_text(encoding="utf-8"))
    require(report["schema"] == SCHEMA and report["status"] == "passed" and report["run_mode"] in {"full", "smoke"}, "Unsupported report")
    smoke = report["run_mode"] == "smoke"
    seeds, base_epochs, sft_epochs = ((DEFAULT_SEEDS[0],), 2, 2) if smoke else (DEFAULT_SEEDS, BASE_EPOCHS, SFT_EPOCHS)
    require(digest(report["design"]) == digest(design(seeds, base_epochs, sft_epochs)), "Reported design differs from the frozen run mode")
    require(report["sources_sha256"] == source_metadata(), "Source identity differs from the report")
    loaded = {}
    for name in ("datasets.json", "evaluation.jsonl", "ranking.jsonl", "patch.jsonl"):
        path = directory / name
        content = path.read_text(encoding="utf-8")
        rows = json.loads(content) if name.endswith(".json") else [json.loads(line) for line in content.splitlines()]
        require(file_metadata(path, len(rows)) == report["raw_files"][name], f"Raw file identity differs for {name}")
        require(set(row["seed"] for row in rows) == set(seeds), f"Raw seed coverage differs for {name}")
        loaded[name] = rows
    require([row["seed"] for row in report["seeds"]] == [row["seed"] for row in loaded["datasets.json"]] == list(seeds),
            "Report seed order differs from raw datasets")
    for result, data in zip(report["seeds"], loaded["datasets.json"]):
        seed = result["seed"]
        base, sft, probes, development = verify_partitions(data)
        candidates = [prompt for prompt in sft if prompt.template in SINGLETON_TEMPLATES]
        legacy, revised = data["legacy_facts"], data["revised_facts"]
        rs = data["data_seeds"]
        base_schedule = batches(len(base), base_epochs, rs["base_batches"])
        sft_schedule = batches(len(sft), sft_epochs, rs["sft_batches"])
        base_training = result["base"]["training"]
        verify_training(base_training, tensors(base, legacy, "legacy", "full_sequence"), base_schedule, base_epochs,
                        state_sha(text_training_core.make_model(seed, MODEL_CONFIG).state_dict()))
        require(set(result["cells"]) == set(CELLS), "Factorial cells differ")
        cell_datasets = {}
        for cell, (contents, protocol) in CELLS.items():
            dataset = tensors(sft, legacy if contents == "legacy" else revised, protocol, "completion")
            cell_datasets[cell] = dataset
            verify_training(result["cells"][cell]["training"], dataset, sft_schedule, sft_epochs, base_training["state_sha256"])
        for name, labels in ((cell, dataset[1]) for cell, dataset in cell_datasets.items()):
            different = (labels != cell_datasets["C0F0"][1]).sum(dim=1).tolist()
            content, format_name = CELLS[name]
            require(different == [len(prompt.entities) * (content == "revised") + 2 * (format_name == "revised") for prompt in sft],
                    "The factorial cells change unexpected numbers of supervised labels")
        groups = verify_ranking(result, candidates, [row for row in loaded["ranking.jsonl"] if row["seed"] == seed], rs["random_replacement"])
        for name, replaced in groups.items():
            dataset = tensors(sft, revised, "revised", "completion", replaced=replaced, legacy=legacy)
            require(int((dataset[1] != cell_datasets["C1F1"][1]).sum()) == REPLACEMENTS, "Replacement label budget differs")
            verify_training(result["attribution"]["replacement_arms"][name]["training"], dataset, sft_schedule, sft_epochs, base_training["state_sha256"])
        verify_evaluations(result, data, [row for row in loaded["evaluation.jsonl"] if row["seed"] == seed], development)
        models = verify_checkpoints(directory, result)
        require(sum(parameter.numel() for parameter in models["base"].parameters()) == report["parameter_count"], "Parameter count differs")
        verify_patch(result, data, [row for row in loaded["patch.jsonl"] if row["seed"] == seed], models, probes["paraphrase"])
    require(report["aggregate"] == aggregate(report["seeds"]), "Aggregate effects do not match seed summaries")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out-dir", type=Path, help="Fresh directory for a new run and its raw evidence")
    mode.add_argument("--verify", type=Path, help="Verify a completed raw evidence directory")
    parser.add_argument("--smoke", action="store_true", help="Use two epochs and one seed to check the execution path")
    options = parser.parse_args()
    if options.verify:
        if options.smoke:
            parser.error("--smoke requires --out-dir")
        verify(options.verify)
    else:
        run(options.out_dir, options.smoke)
    print("Fine-tuning and attribution evidence verified", flush=True)
