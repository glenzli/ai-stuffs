"""Train paired-prior decoders and replay their fixed-weight predictions on held-out layouts."""

from fractions import Fraction
from itertools import combinations, product

import numpy as np
import torch
from torch.nn import functional as F

from learning_core import configure_cpu, environment_metadata, parameter_count
from mechanism_lab import identity, parse_cli, read_json, require, save_evidence, verify_evidence
from text_training_core import make_model


SCHEMA = "context-rule-inference-v1"
SEEDS = (11, 29, 47)
MODULUS = 7
VALUES = tuple(range(MODULUS))
ARMS = {"plus_prior": 4, "minus_prior": 1}
PRIOR_DENOMINATOR = 5
NOISE_DENOMINATOR = 5
OBSERVED_CORRECT = (NOISE_DENOMINATOR - 1) * (MODULUS - 1)
CONDITIONS = ("ambiguous", "supports_plus", "supports_minus", "split_evidence", "split_reversed")
PREFIX_TOKENS = 5
X_START = 1 + MODULUS ** 2
Y_START = X_START + MODULUS
MODEL_CONFIG = {"vocab_size": Y_START + MODULUS, "width": 64, "depth": 2, "heads": 4, "context": PREFIX_TOKENS}
BATCH_SIZE = 128
UPDATES = 1600
FIT_BATCHES = 8
LEARNING_RATE = 0.0015
WEIGHT_DECAY = 0.01


def held_out(x1, x2, anchor, query):
    return (x1 + x2 + 2 * anchor + query) % 3 == 0


def split_layouts():
    training = [[], [], []]
    test = []
    for x1, x2, anchor, query in product(VALUES, repeat=4):
        if query in (x1, x2, anchor):
            continue
        layout = (x1, x2, anchor, query)
        if held_out(*layout):
            test.append(layout)
        else:
            training[int(x1 != anchor) + int(x2 != anchor)].append(layout)
    return [np.array(group, dtype=np.int64) for group in training], set(test)


def token_ids(x1, y1, x2, y2, anchor, observed, query):
    # Each centered pair has its own learned embedding. The raw anchor tokens retain the full input identity.
    d1 = 1 + MODULUS * ((x1 - anchor) % MODULUS) + (y1 - observed) % MODULUS
    d2 = 1 + MODULUS * ((x2 - anchor) % MODULUS) + (y2 - observed) % MODULUS
    return np.stack((d1, d2, anchor + X_START, observed + Y_START,
                     (query - anchor) % MODULUS + X_START), axis=-1)


def sampled_batch(rng, plus_weight, layouts):
    # Identical RNG draws in the paired arms. Only the slope threshold changes.
    group = np.minimum(rng.integers(4, size=BATCH_SIZE), 2)
    inputs = np.empty((BATCH_SIZE, 4), dtype=np.int64)
    for index, options in enumerate(layouts):
        selected = group == index
        inputs[selected] = options[rng.integers(len(options), size=int(selected.sum()))]
    x1, x2, anchor, query = inputs.T
    slope = np.where(rng.integers(PRIOR_DENOMINATOR, size=BATCH_SIZE) < plus_weight, 1, -1)
    intercept = rng.integers(MODULUS, size=BATCH_SIZE)
    corrupt = rng.integers(NOISE_DENOMINATOR, size=(2, BATCH_SIZE)) == 0
    e1, e2 = rng.integers(1, MODULUS, size=(2, BATCH_SIZE)) * corrupt
    observed = (slope * anchor + intercept) % MODULUS
    tokens = token_ids(x1, (slope * x1 + intercept + e1) % MODULUS,
                       x2, (slope * x2 + intercept + e2) % MODULUS,
                       anchor, observed, query)
    labels = (slope * query + intercept - observed) % MODULUS
    return torch.from_numpy(tokens), torch.from_numpy(labels)


def answer_logits(model, inputs):
    return model(inputs)[:, -1, Y_START:]


def train(model, seed, plus_weight, layouts):
    rng = np.random.default_rng(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    for _ in range(UPDATES):
        inputs, labels = sampled_batch(rng, plus_weight, layouts)
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(answer_logits(model, inputs), labels)
        loss.backward()
        optimizer.step()


@torch.inference_mode()
def fit_readout(model, seed, plus_weight, layouts):
    # No optimizer sees this separate draw. It measures fit to the training distribution.
    rng = np.random.default_rng([seed, 1])
    losses = []
    for _ in range(FIT_BATCHES):
        inputs, labels = sampled_batch(rng, plus_weight, layouts)
        losses.append(float(F.cross_entropy(answer_logits(model.eval(), inputs), labels)))
    return sum(losses) / len(losses)


def build_probes(test_layouts):
    probes = []

    def add(pair, condition, demos, query):
        x1, x2, anchor = (x for x, _ in demos)
        observed = demos[-1][1]
        plus = (observed + query - anchor) % MODULUS
        minus = (observed - query + anchor) % MODULUS
        require((x1, x2, anchor, query) in test_layouts, "Probe layout appeared in training")
        require({plus, minus}.isdisjoint(y for _, y in demos), "Probe can be solved by copying a label")
        probes.append({"pair": pair, "condition": condition, "demos": [list(demo) for demo in demos],
                       "query": query, "plus_answer": plus, "minus_answer": minus})

    for anchor, query in product(VALUES, repeat=2):
        if (anchor, anchor, anchor, query) not in test_layouts:
            continue
        # Exclude the reflected query, which could map to the other slope's query answer.
        eligible = sorted(set(VALUES) - {anchor, query, (2 * anchor - query) % MODULUS})
        for observed in VALUES:
            final = (anchor, observed)
            add(f"{anchor}-{query}-{observed}", "ambiguous", (final, final, final), query)
            for left, right in combinations(eligible, 2):
                if (left, right, anchor, query) not in test_layouts:
                    continue
                pair = f"{anchor}-{query}-{observed}-{left}-{right}"
                x1, x2 = (right, left) if (anchor + query + observed + left + right) % 2 else (left, right)
                plus = [(x, (observed + x - anchor) % MODULUS) for x in (x1, x2)]
                minus = [(x, (observed - x + anchor) % MODULUS) for x in (x1, x2)]
                add(pair, "supports_plus", (*plus, final), query)
                add(pair, "supports_minus", (*minus, final), query)
                add(pair, "split_evidence", (plus[0], minus[1], final), query)
                add(pair, "split_reversed", (minus[1], plus[0], final), query)
    return probes


def bayes_weights(demos, query, plus_weight):
    weights = [0] * MODULUS
    anchor, observed = demos[-1]
    # Common denominators from uniform offsets and the observation model cancel.
    for (slope, slope_weight), intercept in product(((1, plus_weight), (-1, PRIOR_DENOMINATOR - plus_weight)), VALUES):
        if (slope * anchor + intercept) % MODULUS != observed:
            continue
        weight = slope_weight
        for x, y in demos[:-1]:
            weight *= OBSERVED_CORRECT if (slope * x + intercept) % MODULUS == y else 1
        weights[(slope * query + intercept) % MODULUS] += weight
    return weights


def expected_plus_weights(condition, plus_weight):
    minus_weight = PRIOR_DENOMINATOR - plus_weight
    if condition == "supports_plus":
        plus_weight *= OBSERVED_CORRECT ** 2
    if condition == "supports_minus":
        minus_weight *= OBSERVED_CORRECT ** 2
    return Fraction(plus_weight, plus_weight + minus_weight)


@torch.inference_mode()
def evaluate(seed, models, probes):
    inputs = torch.from_numpy(np.stack([
        token_ids(*probe["demos"][0], *probe["demos"][1], *probe["demos"][2], probe["query"]) for probe in probes
    ]))
    anchor_outputs = torch.tensor([probe["demos"][-1][1] for probe in probes])
    relative_columns = (torch.arange(MODULUS) - anchor_outputs[:, None]) % MODULUS
    logits = {}
    for arm, model in models.items():
        relative_logits = torch.cat([answer_logits(model, batch) for batch in inputs.split(BATCH_SIZE)])
        logits[arm] = relative_logits.gather(1, relative_columns).tolist()
    rows = []
    for index, probe in enumerate(probes):
        demos, query = probe["demos"], probe["query"]
        fallback = next((y for x, y in reversed(demos) if x == query), demos[-1][1])
        readouts = {}
        for arm, plus_weight in ARMS.items():
            weights = bayes_weights(demos, query, plus_weight)
            require(Fraction(weights[probe["plus_answer"]], sum(weights)) == expected_plus_weights(probe["condition"], plus_weight),
                    f"Bayes likelihood disagrees with the closed form for {probe['condition']}")
            readouts[arm] = {"logits": logits[arm][index], "bayes_weights": weights}
        rows.append({"seed": seed, **probe, "lookup_else_copy_last": fallback, "arms": readouts})
    return rows


def summarize(rows):
    conditions = {condition: np.array([i for i, row in enumerate(rows) if row["condition"] == condition])
                  for condition in CONDITIONS}
    pairs = [conditions[condition] for condition in CONDITIONS[1:]]
    require(all(len({(rows[i]["seed"], rows[i]["pair"]) for i in indices}) == 1
                for indices in zip(*pairs, strict=True)), "Context pairs out of order")
    supports_plus, supports_minus, split, reversed_split = pairs
    samples = np.arange(len(rows))
    plus_answer = np.array([row["plus_answer"] for row in rows])
    minus_answer = np.array([row["minus_answer"] for row in rows])
    lookup = np.array([row["lookup_else_copy_last"] for row in rows])
    observed = np.array([[y for _, y in row["demos"]] for row in rows])
    by_arm, prior = {}, {}
    for arm in ARMS:
        logits = np.array([row["arms"][arm]["logits"] for row in rows])
        require(np.isfinite(logits).all(), "Nonfinite trained logits")
        log_probabilities = logits - np.logaddexp.reduce(logits, axis=1, keepdims=True)
        probabilities = np.exp(log_probabilities)
        weights = np.array([row["arms"][arm]["bayes_weights"] for row in rows])
        bayes = weights / weights.sum(axis=1, keepdims=True)
        plus, exact_plus = probabilities[samples, plus_answer], bayes[samples, plus_answer]
        top, exact_top = probabilities.argmax(axis=1), bayes.argmax(axis=1)
        tv = np.abs(probabilities - bayes).sum(axis=1) / 2
        entropy_log = np.log(bayes, where=bayes > 0, out=np.zeros_like(bayes))
        excess_log_loss = (bayes * (entropy_log - log_probabilities)).sum(axis=1)
        by_arm[arm] = {
            "conditions": {
                condition: {"n": len(indices), "model_plus_mass": float(plus[indices].mean()),
                            "bayes_plus_mass": float(exact_plus[indices].mean()),
                            "top_matches_bayes": int((top[indices] == exact_top[indices]).sum()),
                            "mean_tv": float(tv[indices].mean()),
                            "mean_excess_log_loss": float(excess_log_loss[indices].mean()),
                            "top_copies_any_demo": int((top[indices, None] == observed[indices]).any(axis=1).sum()),
                            "lookup_matches_bayes": int((lookup[indices] == exact_top[indices]).sum())}
                for condition, indices in conditions.items()
            },
            "paired_evidence": {
                "n": len(supports_plus), "model_plus_shift": float((plus[supports_plus] - plus[supports_minus]).mean()),
                "bayes_plus_shift": float((exact_plus[supports_plus] - exact_plus[supports_minus]).mean()),
                "both_top_choices_match": int(((top[supports_plus] == plus_answer[supports_plus])
                                               & (top[supports_minus] == minus_answer[supports_minus])).sum()),
            },
            "paired_order": {
                "n": len(split), "model_mean_tv": float(np.abs(probabilities[split] - probabilities[reversed_split]).sum(axis=1).mean() / 2),
                "bayes_mean_tv": float(np.abs(bayes[split] - bayes[reversed_split]).sum(axis=1).mean() / 2),
            },
        }
        prior[arm] = plus[conditions["ambiguous"]]
    return {"models": by_arm, "paired_prior": {"n": len(prior["plus_prior"]),
                                               "model_plus_shift": float((prior["plus_prior"] - prior["minus_prior"]).mean()),
                                               "bayes_plus_shift": (ARMS["plus_prior"] - ARMS["minus_prior"]) / PRIOR_DENOMINATOR}}


def measure(directory, train_new, snapshots):
    train_layouts, test_layouts = split_layouts()
    probes = build_probes(test_layouts)
    expected = {f"checkpoints/seed-{seed}-{arm}.pt" for seed in SEEDS for arm in ARMS}
    if not train_new:
        require(set(snapshots) == expected, "Unexpected context rule inference checkpoint set")
    seeds, rows = [], []
    for seed in SEEDS:
        models, fit = {}, {}
        for arm, plus_weight in ARMS.items():
            model = make_model(seed, MODEL_CONFIG)
            params = parameter_count(model)
            start_ce = fit_readout(model, seed, plus_weight, train_layouts)
            relative = f"checkpoints/seed-{seed}-{arm}.pt"
            if train_new:
                train(model.train(), seed, plus_weight, train_layouts)
                torch.save(model.state_dict(), directory / relative)
                snapshots[relative] = identity(directory / relative)
            require(identity(directory / relative) == snapshots[relative], f"Checkpoint identity differs for {relative}")
            state = torch.load(directory / relative, map_location="cpu", weights_only=True)
            model.load_state_dict(state, strict=True)
            models[arm] = model.eval().requires_grad_(False)
            final_ce = fit_readout(model, seed, plus_weight, train_layouts)
            fit[arm] = {"initial_ce": start_ce, "final_ce": final_ce}
        observed = evaluate(seed, models, probes)
        rows.extend(observed)
        seeds.append({"seed": seed, "fit": fit, **summarize(observed)})
    design = {
        "modulus": MODULUS, "plus_prior_weights": ARMS, "prior_denominator": PRIOR_DENOMINATOR,
        "noisy_demo_likelihood": {"correct": OBSERVED_CORRECT, "each_incorrect": 1,
                                  "denominator": OBSERVED_CORRECT + MODULUS - 1},
        "model": MODEL_CONFIG, "parameter_count": params,
        "conditions": list(CONDITIONS), "updates": UPDATES, "batch_size": BATCH_SIZE,
        "prefix_tokens": PREFIX_TOKENS, "input_tokens": PREFIX_TOKENS * BATCH_SIZE * UPDATES,
        "supervised_tokens": BATCH_SIZE * UPDATES, "optimizer": "AdamW", "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY, "train_layouts": sum(len(group) for group in train_layouts),
        "held_out_layouts": len(test_layouts), "training_layout_mixture": [0.25, 0.25, 0.5],
        "vocabulary": ["PAD", *(f"demo({x},{y})" for x, y in product(VALUES, repeat=2)),
                       *(f"x{i}" for i in VALUES), *(f"y{i}" for i in VALUES)],
        "training_target": "One clean query-answer offset from the anchor label; cross entropy over seven offsets.",
        "training_sampler": "Identical NumPy streams within each seed, with the slope threshold as the only treatment.",
        "layout_split": "Query differs from all example inputs; hold out (x1 + x2 + 2 * anchor + query) mod 3 == 0.",
        "observations": "Independent noise in the first two demonstration labels; clean last anchor and query answer.",
        "encoding": "Two centered (x,y) pair tokens, two raw anchor tokens, and a centered query x token.",
        "logits": "Seven logits indexed by absolute answer after undoing the anchor translation.",
        "fit_readout_examples": FIT_BATCHES * BATCH_SIZE,
    }
    report = {"schema": SCHEMA, "status": "passed", "runtime": environment_metadata(), "design": design,
              "seeds": seeds, "aggregate": summarize(rows)}
    return report, {"evaluation.jsonl": rows}


if __name__ == "__main__":
    args = parse_cli(__doc__)
    configure_cpu(1)
    if args.verify:
        saved = read_json(args.verify / "report.json")
        report, streams = measure(args.verify, False, saved["snapshots"])
        verify_evidence(args.verify, saved, report, streams)
        print(f"Verified {args.verify} from saved training checkpoints")
    else:
        args.out_dir.mkdir(parents=True, exist_ok=False)
        (args.out_dir / "checkpoints").mkdir()
        snapshots = {}
        report, streams = measure(args.out_dir, True, snapshots)
        save_evidence(args.out_dir, report, streams, snapshots)
        print(f"Wrote {args.out_dir}")
