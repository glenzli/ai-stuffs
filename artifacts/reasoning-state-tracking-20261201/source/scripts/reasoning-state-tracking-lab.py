"""Train four state trackers from scratch and replay their saved predictions."""

from dataclasses import dataclass
import math

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from learning_core import DecoderBlock, ModelConfig, configure_cpu, environment_metadata
from mechanism_lab import identity, parse_cli, read_json, require, save_evidence, verify_evidence


SCHEMA = "reasoning-state-tracking-v1"
SEEDS, DATA_SEED = (11, 29, 47), 20261201
ARMS = ("direct", "state_tokens", "fillers", "latent")
PERMUTATIONS = (
    (1, 2, 3, 4, 0), (4, 0, 1, 2, 3), (0, 2, 1, 4, 3), (2, 1, 3, 0, 4),
    (3, 0, 4, 2, 1), (3, 4, 0, 1, 2), (4, 2, 3, 1, 0), (1, 4, 0, 3, 2),
)
STATE_COUNT = len(PERMUTATIONS[0])
FILLER = STATE_COUNT
HELD_PAIRS = ((0, 3), (2, 6), (5, 1), (7, 4))
TRAIN_PROGRAMS = {2: 48, 3: 288, 4: 384, 5: 384, 6: 384}
HELD_PROGRAMS = {2: 12, 3: 40, 4: 48, 5: 48, 6: 48}
PAIR_PROGRAMS = {2: 4, 3: 24, 4: 32, 5: 32, 6: 32}
LONGER_PROGRAMS = {8: 48, 12: 48, 24: 48}
TRAIN_PROBE_PROGRAMS = 24
WIDTH, DEPTH, HEADS, FF_MULTIPLIER = 32, 2, 4, 2
DISTANCE_SLOPES = (0.0, 0.15, 0.4, 1.0)
EPOCHS, BATCH_SIZE, LEARNING_RATE, WEIGHT_DECAY = 10, 96, 0.003, 0.01
EVALUATION_BATCH_SIZE = 120


@dataclass(frozen=True)
class Cases:
    program: Tensor
    start: Tensor
    target: Tensor

    def __len__(self):
        return len(self.start)

    def __getitem__(self, indices):
        return Cases(self.program[indices], self.start[indices], self.target[indices])


def has_held_pair(program):
    return any(pair in HELD_PAIRS for pair in zip(program, program[1:]))


def sample_programs(rng, length, count, require_held_pair, exclude=()):
    rejected, selected = set(exclude), []
    while len(selected) < count:
        program = tuple(rng.integers(len(PERMUTATIONS), size=length).tolist())
        if program not in rejected and has_held_pair(program) == require_held_pair:
            selected.append(program)
            rejected.add(program)
    return selected


def trace(program, start):
    states, permutations = [], np.asarray(PERMUTATIONS)
    for op in program.T:
        start = permutations[op, start]
        states.append(start)
    return np.stack(states, axis=1)


def make_cases(programs):
    programs = np.repeat(np.asarray(programs), STATE_COUNT, axis=0)
    start = np.tile(np.arange(STATE_COUNT), len(programs) // STATE_COUNT)
    return Cases(torch.from_numpy(programs), torch.from_numpy(start), torch.from_numpy(trace(programs, start)))


def data():
    rng = np.random.default_rng(DATA_SEED)
    known_states = list(range(STATE_COUNT))
    require(all(sorted(p) == known_states for p in PERMUTATIONS), "Each operation must be a bijection")
    require(len(set(PERMUTATIONS)) == len(PERMUTATIONS), "Operations must be distinct")
    require(any(tuple(a[x] for x in b) != tuple(b[x] for x in a)
                for a in PERMUTATIONS for b in PERMUTATIONS), "Operations must not all commute")
    programs = {key: {} for key in ("train", "train_probe", "held_compositions", "held_pairs", "longer")}
    for length, count in TRAIN_PROGRAMS.items():
        train = sample_programs(rng, length, count, require_held_pair=False)
        programs["train"][length] = train
        programs["train_probe"][length] = train[:TRAIN_PROBE_PROGRAMS]
        programs["held_compositions"][length] = sample_programs(
            rng, length, HELD_PROGRAMS[length], require_held_pair=False, exclude=train,
        )
        programs["held_pairs"][length] = sample_programs(rng, length, PAIR_PROGRAMS[length], require_held_pair=True)
        # Each start state is used with each program. A prefix of bijections visits every possible
        # incoming state across those starts, so operation coverage here checks the local support.
        require(all(len(set(column)) == len(PERMUTATIONS) for column in zip(*train)),
                f"Training misses a primitive operation at some position of length {length}")
    for length, count in LONGER_PROGRAMS.items():
        programs["longer"][length] = sample_programs(rng, length, count, require_held_pair=False)
    splits = {name: {length: make_cases(pool) for length, pool in groups.items()}
              for name, groups in programs.items()}
    records = [{"split": name, "length": length, "program": list(program)}
               for name, groups in programs.items() for length, pool in groups.items() for program in pool]
    return splits, records


class StateDecoder(nn.Module):
    """Same parameter shapes and position cues, with a choice of what each slot can carry."""

    def __init__(self):
        super().__init__()
        config = ModelConfig(width=WIDTH, depth=DEPTH, heads=HEADS, dropout=0, ff_multiplier=FF_MULTIPLIER)
        self.states = nn.Embedding(STATE_COUNT + 1, WIDTH)
        self.operations = nn.Embedding(len(PERMUTATIONS), WIDTH)
        self.last_slot = nn.Parameter(torch.zeros(WIDTH))
        self.blocks = nn.ModuleList(DecoderBlock(config) for _ in range(DEPTH))
        self.norm = nn.LayerNorm(WIDTH)
        self.readout = nn.Linear(WIDTH, STATE_COUNT + 1)
        self.register_buffer("slopes", torch.tensor(DISTANCE_SLOPES), persistent=False)
        nn.init.normal_(self.states.weight, std=0.6)
        nn.init.normal_(self.operations.weight, std=0.6)

    def apply_blocks(self, hidden, query_positions, key_positions, past=None):
        # Logical coordinates align each decoder query with one prompt operation. Causality
        # follows physical order: the prompt precedes all decoder slots, including slot one.
        distance = (query_positions[:, None] - key_positions[None, :]).abs()
        bias = -self.slopes[None, :, None, None] * distance
        physical_keys = torch.arange(len(key_positions))
        physical_queries = physical_keys[-len(query_positions):]
        bias = bias.masked_fill(physical_keys > physical_queries[:, None], -torch.inf)
        caches = []
        for index, block in enumerate(self.blocks):
            hidden, cache = block(hidden, bias, None if past is None else past[index])
            caches.append(cache)
        return hidden, caches

    def prefix(self, cases):
        operations = self.operations(cases.program)
        positions = torch.arange(operations.shape[1] + 1)
        hidden = torch.cat((self.states(cases.start)[:, None], operations), dim=1)
        _, cache = self.apply_blocks(hidden, positions, positions)
        return operations, positions, cache

    def slots(self, carried, prefix, positions, slot_keys, cache):
        operations, source_positions, _ = prefix
        at_end = positions == operations.shape[1]
        hidden = carried + operations[:, positions - 1] + at_end[None, :, None] * self.last_slot
        key_positions = torch.cat((source_positions, slot_keys))
        hidden, cache = self.apply_blocks(hidden, positions, key_positions, cache)
        return self.norm(hidden), cache

    def supervised(self, cases, arm, prefix):
        _, source_positions, cache = prefix
        positions = source_positions[1:]
        start = self.states(cases.start)[:, None]
        if arm == "direct":
            terminal = positions[-1:]
            hidden, _ = self.slots(start, prefix, terminal, terminal, cache)
            return self.readout(hidden)
        if arm == "latent":
            hidden = start
            for position in positions.split(1):
                hidden, _ = self.slots(hidden, prefix, position, position, cache)
            return self.readout(hidden)
        previous = torch.cat((cases.start[:, None], labels(cases, arm)[:, :-1]), dim=1)
        hidden, _ = self.slots(self.states(previous), prefix, positions, positions, cache)
        return self.readout(hidden)

    def generate(self, cases, prefix, splice=None):
        _, positions, cache = prefix
        positions = positions[1:]
        previous, generated = cases.start, []
        for index, position in enumerate(positions.split(1)):
            hidden, cache = self.slots(self.states(previous)[:, None], prefix, position, positions[:index + 1], cache)
            previous = self.readout(hidden[:, 0]).argmax(dim=-1)
            if splice is not None and index == splice[0]:
                previous = splice[1]
            generated.append(previous)
        return torch.stack(generated, dim=1)


def labels(cases, arm):
    if arm == "state_tokens":
        return cases.target
    terminal = cases.target[:, -1:]
    if arm == "fillers":
        return torch.cat((torch.full_like(cases.target[:, :-1], FILLER), terminal), dim=1)
    return terminal


def new_model(seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return StateDecoder().cpu()


def batches(train, rng):
    schedule = []
    for length, cases in train.items():
        indices = rng.permutation(len(cases))
        for first in range(0, len(cases), BATCH_SIZE):
            schedule.append((length, indices[first:first + BATCH_SIZE]))
    for index in rng.permutation(len(schedule)):
        length, selected = schedule[index]
        yield train[length][selected]


def train(seed, arm, training, path):
    model = new_model(seed)
    rng = np.random.default_rng(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY, foreach=False)
    for _ in range(EPOCHS):
        for cases in batches(training, rng):
            optimizer.zero_grad(set_to_none=True)
            logits = model.supervised(cases, arm, model.prefix(cases))
            expected = labels(cases, arm)
            F.cross_entropy(logits.flatten(0, 1), expected.flatten()).backward()
            optimizer.step()
    with path.open("xb") as file:
        np.savez_compressed(file, **{key: tensor.numpy() for key, tensor in model.state_dict().items()})


def load_model(seed, path):
    model = new_model(seed)
    params = model.state_dict()
    with np.load(path, allow_pickle=False) as arrays:
        require(set(arrays.files) == set(params), f"Unexpected parameter keys in {path}")
        for key, parameter in params.items():
            values = arrays[key]
            require(values.shape == parameter.shape and values.dtype == np.float32 and np.isfinite(values).all(),
                    f"Invalid array for {key} in {path}")
            params[key] = torch.from_numpy(values)
    model.load_state_dict(params)
    return model.eval()


@torch.inference_mode()
def predict(cases, models):
    output = {}
    for arm, model in models.items():
        prefix = model.prefix(cases)
        teacher = model.supervised(cases, arm, prefix).argmax(dim=-1)
        if arm in ("direct", "latent"):
            output[arm] = {"greedy": teacher[:, 0].tolist()}
            continue
        greedy = model.generate(cases, prefix)
        output[arm] = {"greedy": greedy.tolist(), "teacher": teacher.tolist()}
        if arm == "state_tokens":
            # Replace one emitted symbol, with a legal state different from both the original
            # symbol and the true state. Keep the entire problem and all earlier tokens fixed.
            cut = cases.program.shape[1] // 2
            wrong = (cases.target[:, cut - 1] + 1) % STATE_COUNT
            wrong = torch.where(wrong == greedy[:, cut - 1], (wrong + 1) % STATE_COUNT, wrong)
            edited = model.generate(cases, prefix, splice=(cut - 1, wrong))
            suffix = trace(cases.program[:, cut:].numpy(), wrong.numpy())
            require(torch.equal(edited[:, :cut - 1], greedy[:, :cut - 1]), "An earlier prediction changed")
            require(torch.all(edited[:, cut - 1] == wrong) and torch.all(wrong != greedy[:, cut - 1]),
                    "A planned edit did not replace the original state")
            require(np.all(suffix[:, -1] != cases.target[:, -1].numpy()), "Counterfactual endpoints must differ")
            output[arm]["intervention"] = [
                {"step": cut, "edited_trace": tokens, "target_suffix": expected}
                for tokens, expected in zip(edited.tolist(), suffix.tolist(), strict=True)
            ]
    return [
        {"program": program, "start": start, "target": target,
         "predictions": {arm: {mode: items[index] for mode, items in predictions.items()}
                         for arm, predictions in output.items()}}
        for index, (program, start, target)
        in enumerate(zip(cases.program.tolist(), cases.start.tolist(), cases.target.tolist(), strict=True))
    ]


def tally(rows):
    counts = {arm: {"terminal": 0} for arm in ARMS}
    counts["state_tokens"].update(teacher_terminal=0, teacher_steps=0, free_steps=0, trajectory=0,
                                  local_steps=0, valid_trajectory=0, terminal_wrong_trace=0)
    counts["fillers"].update(scheduled_terminal=0, generated_format=0)
    edits = dict(eligible=0, follows_terminal=0, follows_suffix=0, original_terminal=0)
    copy_start = 0
    for row in rows:
        result, target = row["predictions"], row["target"]
        copy_start += row["start"] == target[-1]
        for arm in ("direct", "latent"):
            counts[arm]["terminal"] += result[arm]["greedy"] == target[-1]
        state = result["state_tokens"]
        greedy, teacher = state["greedy"], state["teacher"]
        terminal_hit, complete = greedy[-1] == target[-1], greedy == target
        counts["state_tokens"]["terminal"] += terminal_hit
        counts["state_tokens"]["teacher_terminal"] += teacher[-1] == target[-1]
        counts["state_tokens"]["teacher_steps"] += sum(a == b for a, b in zip(teacher, target, strict=True))
        counts["state_tokens"]["free_steps"] += sum(a == b for a, b in zip(greedy, target, strict=True))
        counts["state_tokens"]["trajectory"] += complete
        counts["state_tokens"]["valid_trajectory"] += all(token < STATE_COUNT for token in greedy)
        counts["state_tokens"]["terminal_wrong_trace"] += terminal_hit and not complete
        previous = [row["start"], *greedy[:-1]]
        counts["state_tokens"]["local_steps"] += sum(
            before < STATE_COUNT and PERMUTATIONS[op][before] == after
            for before, op, after in zip(previous, row["program"], greedy, strict=True)
        )
        if complete:
            edit = state["intervention"]
            expected, changed = edit["target_suffix"], edit["edited_trace"]
            edits["eligible"] += 1
            edits["follows_terminal"] += changed[-1] == expected[-1]
            edits["follows_suffix"] += changed[edit["step"]:] == expected
            edits["original_terminal"] += changed[-1] == target[-1]
        filler = result["fillers"]
        counts["fillers"]["terminal"] += filler["greedy"][-1] == target[-1]
        counts["fillers"]["scheduled_terminal"] += filler["teacher"][-1] == target[-1]
        counts["fillers"]["generated_format"] += (
            all(token == FILLER for token in filler["greedy"][:-1]) and filler["greedy"][-1] < STATE_COUNT
        )
    return {"n": len(rows), "step_n": sum(len(row["target"]) for row in rows),
            "copy_start": copy_start, "arms": counts, "intervention": edits}


def summarize(grouped, split_names):
    result = {}
    for split in split_names:
        by_length = grouped[split]
        result[split] = {
            "all_lengths": tally([row for rows in by_length.values() for row in rows]),
            "by_length": {str(length): tally(rows) for length, rows in by_length.items()},
        }
    return result


def compute_budget(length, arm):
    serial_slots = 1 if arm == "direct" else length
    prefix_keys = length + 1
    query_key_pairs = serial_slots * (prefix_keys + 1)
    if arm in ("state_tokens", "fillers"):
        query_key_pairs += serial_slots * (serial_slots - 1) // 2
    return {"prompt_positions": prefix_keys, "decoder_positions": serial_slots,
            "visible_tokens": length if arm in ("state_tokens", "fillers") else 1,
            "serial_slots": serial_slots,
            "causal_pairs_per_block": prefix_keys * (prefix_keys + 1) // 2 + query_key_pairs}


def design(training, evaluation):
    prompts_per_epoch = {length: len(cases) for length, cases in training.items()}
    updates = EPOCHS * sum(math.ceil(prompts / BATCH_SIZE) for prompts in prompts_per_epoch.values())
    reference_lengths = sorted({length for group in evaluation.values() for length in group})
    return {
        "model_parameters": sum(parameter.numel() for parameter in new_model(SEEDS[0]).parameters()),
        "width": WIDTH, "depth": DEPTH, "heads": HEADS, "ff_multiplier": FF_MULTIPLIER,
        "position_distance_slopes": list(DISTANCE_SLOPES),
        "state_count": STATE_COUNT, "operations": [list(p) for p in PERMUTATIONS],
        "filler_id": FILLER, "held_adjacent_pairs": [list(pair) for pair in HELD_PAIRS],
        "arms": list(ARMS), "train_lengths": list(TRAIN_PROGRAMS), "data_seed": DATA_SEED,
        "training": {
            "epochs": EPOCHS, "batch_size": BATCH_SIZE, "optimizer": "AdamW",
            "learning_rate": LEARNING_RATE, "weight_decay": WEIGHT_DECAY, "updates": updates,
            "distinct_examples": sum(prompts_per_epoch.values()),
            "examples_seen": EPOCHS * sum(prompts_per_epoch.values()),
            "arms": {arm: {
                "supervised_positions": EPOCHS * sum(
                    prompts * (length if arm in ("state_tokens", "fillers") else 1)
                    for length, prompts in prompts_per_epoch.items()),
                "decoder_positions": EPOCHS * sum(
                    prompts * compute_budget(length, arm)["decoder_positions"]
                    for length, prompts in prompts_per_epoch.items()),
            } for arm in ARMS},
        },
        "inference": {str(length): {arm: compute_budget(length, arm) for arm in ARMS}
                      for length in reference_lengths},
    }


def measure(directory, train_new, snapshots):
    splits, program_records = data()
    training = splits.pop("train")
    per_seed, raw = [], []
    by_split = {split: {length: [] for length in groups} for split, groups in splits.items()}
    names = {(seed, arm): f"checkpoints/seed-{seed}-{arm}.npz" for seed in SEEDS for arm in ARMS}
    if not train_new:
        require(set(snapshots) == set(names.values()), "Unexpected state-tracking checkpoint set")
    for seed in SEEDS:
        models = {}
        for arm in ARMS:
            relative = names[seed, arm]
            path = directory / relative
            if train_new:
                print(f"Training seed {seed}, {arm}", flush=True)
                train(seed, arm, training, path)
                snapshots[relative] = identity(path)
            else:
                require(identity(path) == snapshots[relative], f"Checkpoint identity differs for {relative}")
            models[arm] = load_model(seed, path)
        measured = {}
        for split, groups in splits.items():
            measured[split] = {}
            for length, cases in groups.items():
                rows = []
                for start in range(0, len(cases), EVALUATION_BATCH_SIZE):
                    rows.extend(predict(cases[start:start + EVALUATION_BATCH_SIZE], models))
                measured[split][length] = rows
                by_split[split][length].extend(rows)
                raw.extend({"seed": seed, "split": split, "length": length, **row} for row in rows)
        per_seed.append({"seed": seed, "results": summarize(measured, splits)})
    report = {"schema": SCHEMA, "status": "passed", "runtime": environment_metadata(),
              "design": design(training, splits), "seeds": per_seed, "aggregate": summarize(by_split, splits)}
    return report, {"programs.jsonl": program_records, "predictions.jsonl": raw}


if __name__ == "__main__":
    args = parse_cli(__doc__)
    configure_cpu(1)
    torch.set_num_interop_threads(1)
    if args.verify:
        saved = read_json(args.verify / "report.json")
        report, streams = measure(args.verify, False, saved["snapshots"])
        verify_evidence(args.verify, saved, report, streams)
        print(f"Verified {args.verify} from saved training snapshots")
    else:
        args.out_dir.mkdir(parents=True, exist_ok=False)
        (args.out_dir / "checkpoints").mkdir()
        snapshots = {}
        report, streams = measure(args.out_dir, True, snapshots)
        save_evidence(args.out_dir, report, streams, snapshots)
        print(f"Wrote {args.out_dir}")
