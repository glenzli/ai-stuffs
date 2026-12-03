"""Train paired route policies and replay decoding interventions on frozen graphs."""

from dataclasses import dataclass
import heapq
from itertools import product
import math
import random

import numpy as np
import torch
from torch.nn import functional as F

from learning_core import configure_cpu, environment_metadata, seed_all
from mechanism_lab import changed_value, identity, parse_cli, read_json, require, save_evidence, verify_evidence, write_json


SCHEMA = "rl-critical-decisions-v1"
SEEDS = (11, 29, 47)
DATA_SEED = 20261201
TRAIN_TASKS, TEST_TASKS = 240, 120
PILOT_DATA_SEED, PILOT_POLICY_SEED = 20261130, 101
PILOT_TRAIN_TASKS, PILOT_TEST_TASKS = 160, 72
HORIZON, CHECKPOINT_DEPTH, LANES = 6, 3, 3
ACTIONS = (0, 1)
PATHS = tuple(product(ACTIONS, repeat=HORIZON))
FEATURES = ("signpost", "same_lane", "milestone_lane", "immediate", "two_hop", "action_zero")
TEACHER = (1.30, 0.10, 0.40, 2.75, 0.0, 0.0)
DEMONSTRATIONS, BASE_UPDATES, BASE_LR = 6, 100, 0.06
RL_UPDATES, TASK_BATCH, GROUP_SIZE, RL_LR = 160, 24, 8, 0.055
PILOT_MARGINS = (0.0, 0.8, 1.6, 2.4)
MARGIN = 2.4
BUDGETS = (HORIZON, 2 * HORIZON, 4 * HORIZON, 8 * HORIZON)
ARMS = ("base_greedy", "rl_greedy", "sparse", "opening", "random_position")
RAW_FILES = ("decoding.jsonl", "one-swap.jsonl", "search.jsonl", "probabilities.jsonl")


def score_path(task, actions):
    require(len(actions) == HORIZON, "The terminal verifier needs six actions")
    lanes = [task["start"]]
    for step, action in enumerate(actions):
        lanes.append(task["edges"][step][lanes[-1]][action])
    checkpoint = lanes[CHECKPOINT_DEPTH] == task["checkpoint"]
    endpoint = lanes[-1] == task["target"]
    return {"actions": list(actions), "lanes": lanes, "checkpoint": checkpoint,
            "endpoint": endpoint, "valid": checkpoint and endpoint}


def reachable(edges, start, target):
    states = {start}
    for layer in edges:
        states = {node for state in states for node in layer[state]}
    return target in states


def make_tasks(data_seed, train_count, test_count):
    records = []
    seen = set()
    for offset, (split, count) in enumerate((("train", train_count), ("held_out", test_count))):
        rng = random.Random(data_seed + offset)
        for index in range(count):
            while True:
                edges = [[rng.sample(range(LANES), len(ACTIONS)) for _ in range(LANES)] for _ in range(HORIZON)]
                graph = tuple(node for layer in edges for links in layer for node in links)
                start, checkpoint, target = (rng.randrange(LANES) for _ in range(3))
                if (graph not in seen and reachable(edges[:CHECKPOINT_DEPTH], start, checkpoint)
                        and reachable(edges[CHECKPOINT_DEPTH:], checkpoint, target)):
                    seen.add(graph)
                    break
            records.append({
                "id": f"{split}-{index:03}", "split": split, "start": start, "checkpoint": checkpoint,
                "target": target, "edges": edges,
                "signposts": [[rng.randrange(len(ACTIONS)) for _ in range(LANES)] for _ in range(HORIZON)],
            })
    return records


def graph_features(task):
    values = np.zeros((HORIZON, LANES, len(ACTIONS), len(FEATURES)))
    for step, layer in enumerate(task["edges"]):
        before_checkpoint = step < CHECKPOINT_DEPTH
        milestone = task["checkpoint"] if before_checkpoint else task["target"]
        deadline = CHECKPOINT_DEPTH if before_checkpoint else HORIZON
        for lane, links in enumerate(layer):
            for action, destination in enumerate(links):
                values[step, lane, action] = (
                    action == task["signposts"][step][lane],
                    destination == lane,
                    destination == milestone,
                    step + 1 == deadline and destination == milestone,
                    step + 2 == deadline and milestone in task["edges"][step + 1][destination],
                    action == 0,
                )
    return values


class TrainingGraphs:
    def __init__(self, tasks):
        self.features = torch.tensor(np.stack([graph_features(task) for task in tasks]), dtype=torch.float32)
        self.edges = torch.tensor([task["edges"] for task in tasks], dtype=torch.long)
        self.start = torch.tensor([task["start"] for task in tasks], dtype=torch.long)
        self.checkpoint = torch.tensor([task["checkpoint"] for task in tasks], dtype=torch.long)
        self.target = torch.tensor([task["target"] for task in tasks], dtype=torch.long)

    def sample(self, weights, indices, rng):
        position = self.start[indices]
        observations, actions, action_logprobs = [], [], []
        for step in range(HORIZON):
            features = self.features[indices, step, position]
            logprobs = (features @ weights).log_softmax(dim=-1)
            action = torch.multinomial(logprobs.detach().exp(), 1, generator=rng).squeeze(1)
            observations.append(features)
            actions.append(action)
            action_logprobs.append(logprobs.gather(1, action[:, None]).squeeze(1))
            position = self.edges[indices, step, position, action]
            if step + 1 == CHECKPOINT_DEPTH:
                midpoint = position
        reward = (midpoint == self.checkpoint[indices]) & (position == self.target[indices])
        return (torch.cat(observations), torch.stack(actions), torch.stack(action_logprobs),
                reward.to(torch.float32))


def train_pair(seed, tasks):
    seed_all(seed)
    train = TrainingGraphs(tasks)
    teacher_rng = torch.Generator(device="cpu").manual_seed(seed + 1000)
    rl_rng = torch.Generator(device="cpu").manual_seed(seed + 2000)
    init = torch.nn.Parameter(torch.randn(len(FEATURES), dtype=torch.float32) * 0.05)
    with torch.no_grad():
        every_graph = torch.arange(len(tasks)).repeat_interleave(DEMONSTRATIONS)
        features, actions, _, _ = train.sample(torch.tensor(TEACHER, dtype=torch.float32), every_graph, teacher_rng)
        labels = actions.flatten()

    def imitation_loss(weights):
        return F.cross_entropy(features @ weights, labels)

    optimizer = torch.optim.Adam([init], lr=BASE_LR, foreach=False)
    initial_loss = float(imitation_loss(init).detach())
    for _ in range(BASE_UPDATES):
        optimizer.zero_grad(set_to_none=True)
        imitation_loss(init).backward()
        optimizer.step()
    base = init.detach().clone()
    policy = torch.nn.Parameter(base.clone())
    optimizer = torch.optim.Adam([policy], lr=RL_LR, foreach=False)
    updates = []
    for index in range(RL_UPDATES):
        group_graphs = torch.randperm(len(tasks), generator=rl_rng)[:TASK_BATCH]
        indices = group_graphs.repeat_interleave(GROUP_SIZE)
        _, actions, action_logprobs, reward = train.sample(policy, indices, rl_rng)
        group_rewards = reward.reshape(TASK_BATCH, GROUP_SIZE)
        # Group baselines leave the current rollout out of its own comparison.
        advantages = (group_rewards - group_rewards.mean(1, keepdim=True)) * GROUP_SIZE / (GROUP_SIZE - 1)
        loss = -(advantages.flatten() * action_logprobs.sum(0)).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        passes = group_rewards.sum(1)
        update = {"step": index + 1, "passes": int(passes.sum()),
                  "mixed_groups": int(((passes > 0) & (passes < GROUP_SIZE)).sum()), "loss": float(loss.detach())}
        if index in (0, RL_UPDATES // 2, RL_UPDATES - 1):
            graph = int(group_graphs[0])
            update["first_group"] = {
                "task_id": tasks[graph]["id"], "actions": actions[:, :GROUP_SIZE].T.tolist(),
                "action_logprobs": action_logprobs[:, :GROUP_SIZE].T.detach().tolist(),
                "rewards": reward[:GROUP_SIZE].int().tolist(),
            }
        updates.append(update)
    return {
        "seed": seed, "base": base.tolist(), "rl_initial": base.tolist(), "rl": policy.detach().tolist(),
        "training": {
            "demonstration_tokens": len(labels), "initial_imitation_loss": initial_loss,
            "final_imitation_loss": float(imitation_loss(base)), "rl_updates": updates,
        },
    }


class Inference:
    def __init__(self, task, features, checkpoint):
        self.task = task
        self.features = features
        self.weights = {name: np.asarray(checkpoint[name], dtype=np.float64) for name in ("base", "rl")}
        self.calls = {"base": 0, "rl": 0, "verifier": 0}

    def logits(self, policy, step, position):
        self.calls[policy] += 1
        return self.features[step, position] @ self.weights[policy]

    def verify(self, actions):
        self.calls["verifier"] += 1
        return score_path(self.task, actions)

    def advance(self, position, step, action):
        return self.task["edges"][step][position][action]


def greedy(inference, arm, random_step, margin=MARGIN):
    position = inference.task["start"]
    actions, decisions, swaps = [], [], []
    for step in range(HORIZON):
        base_choice, rl_choice, rl_margin = None, None, None
        if arm != "rl_greedy":
            base_choice = int(inference.logits("base", step, position).argmax())
        if arm in ("rl_greedy", "sparse") or (arm == "opening" and step == 0) or (
                arm == "random_position" and step == random_step):
            rl_logits = inference.logits("rl", step, position)
            rl_choice = int(rl_logits.argmax())
            rl_margin = float(abs(rl_logits[0] - rl_logits[1]))
        borrow = (rl_choice is not None and base_choice is not None and base_choice != rl_choice
                  and (arm != "sparse" or (not swaps and rl_margin >= margin)))
        action = rl_choice if arm == "rl_greedy" or borrow else base_choice
        if borrow:
            swaps.append(step + 1)
        actions.append(action)
        decisions.append({"position": position, "base_top": base_choice, "rl_top": rl_choice, "rl_margin": rl_margin})
        position = inference.advance(position, step, action)
    path = inference.verify(actions)
    return {"path": path, "decisions": decisions, "swaps": swaps, "calls": inference.calls}


def single_swap_audit(inference, base):
    """Replay each single change from the original base path, including its new suffix."""
    base_actions = base["path"]["actions"]
    alternatives = []
    for step, position in enumerate(base["path"]["lanes"][:-1]):
        chosen = int(inference.logits("rl", step, position).argmax())
        if chosen == base_actions[step]:
            continue
        actions = base_actions[:step] + [chosen]
        position = inference.advance(position, step, chosen)
        for suffix in range(step + 1, HORIZON):
            action = int(inference.logits("base", suffix, position).argmax())
            actions.append(action)
            position = inference.advance(position, suffix, action)
        alternatives.append({"step": step + 1, "path": inference.verify(actions)})
    return {"alternatives": alternatives, "calls": inference.calls}


def log_probabilities(logits):
    return logits - np.logaddexp(logits[..., 0], logits[..., 1])[..., None]


@dataclass(frozen=True)
class Prefix:
    actions: tuple
    position: int
    log_probability: float


def base_search(inference):
    """Complete a greedy path first, then expand queued prefixes by base probability."""
    frontier, completed, expansions = [], [], []

    def expand(prefix, follow_greedy=False):
        step = len(prefix.actions)
        logprobs = log_probabilities(inference.logits("base", step, prefix.position))
        greedy_action = int(logprobs.argmax())
        expansions.append(list(prefix.actions))
        child_to_follow = None
        for action in (greedy_action, 1 - greedy_action):
            child = Prefix(prefix.actions + (action,), inference.advance(prefix.position, step, action),
                           prefix.log_probability + float(logprobs[action]))
            if len(child.actions) == HORIZON:
                completed.append({
                    "path": inference.verify(child.actions), "log_probability": child.log_probability,
                    "base_calls_at_completion": inference.calls["base"],
                })
            elif action == greedy_action and follow_greedy:
                child_to_follow = child
            else:
                heapq.heappush(frontier, (-child.log_probability, child.actions, child.position))
        return child_to_follow

    cursor = Prefix((), inference.task["start"], 0.0)
    while cursor is not None:
        cursor = expand(cursor, follow_greedy=True)
    results = {}
    for budget in BUDGETS:
        while inference.calls["base"] < budget:
            priority, actions, position = heapq.heappop(frontier)
            expand(Prefix(actions, position, -priority))
        # Generate candidates using policy scores alone. Use the terminal verifier for selection.
        correct = [index for index, entry in enumerate(completed) if entry["path"]["valid"]]
        choices = correct or range(len(completed))
        selected = max(choices, key=lambda index: completed[index]["log_probability"])
        results[str(budget)] = {"selected_candidate": selected, "calls": inference.calls.copy(),
                                "valid": completed[selected]["path"]["valid"]}
    return {"expansions": expansions, "completed": completed, "budgets": results}


def probability_audit(task, features, checkpoint):
    # The policy depends on the step and visible node. Both actions remain unmasked.
    values = {name: np.exp(log_probabilities(features @ np.asarray(checkpoint[name], dtype=np.float64)))
              for name in ("base", "rl")}
    annotations = [score_path(task, actions) for actions in PATHS]
    result = {"valid_paths": sum(path["valid"] for path in annotations), "arms": {}}
    for name, probabilities in values.items():
        path_probabilities = []
        for path in annotations:
            path_probabilities.append(float(math.prod(
                probabilities[step, path["lanes"][step], action] for step, action in enumerate(path["actions"])
            )))
        require(math.isclose(sum(path_probabilities), 1.0, abs_tol=1e-12), "Path probabilities must sum to one")
        valid_mass = sum(probability for path, probability in zip(annotations, path_probabilities, strict=True) if path["valid"])
        endpoint_mass = sum(probability for path, probability in zip(annotations, path_probabilities, strict=True) if path["endpoint"])
        require(0 < valid_mass <= endpoint_mass, "Every retained graph must have a reachable verified path")
        result["arms"][name] = {
            "path_probabilities": path_probabilities, "valid_mass": valid_mass, "endpoint_mass": endpoint_mass,
            "independent_sampling": {str(budget): 1 - (1 - valid_mass) ** (budget // HORIZON) for budget in BUDGETS},
        }
    return result


def measure_task(seed, task, checkpoint):
    features = graph_features(task)
    random_step = random.Random(f"position-{seed}-{task['id']}").randrange(HORIZON)
    arms = {arm: greedy(Inference(task, features, checkpoint), arm, random_step) for arm in ARMS}
    audit = single_swap_audit(Inference(task, features, checkpoint), arms["base_greedy"])
    search = base_search(Inference(task, features, checkpoint))
    probabilities = probability_audit(task, features, checkpoint)
    for arm, calls in {
        "base_greedy": (HORIZON, 0), "rl_greedy": (0, HORIZON), "sparse": (HORIZON, HORIZON),
        "opening": (HORIZON, 1), "random_position": (HORIZON, 1),
    }.items():
        expected = dict(zip(("base", "rl", "verifier"), (*calls, 1), strict=True))
        require(arms[arm]["calls"] == expected, f"Unexpected policy or verifier cost for {arm}")
    for budget, measurement in search["budgets"].items():
        require(measurement["calls"]["base"] == int(budget) and measurement["calls"]["rl"] == 0,
                "Budgeted search used an unexpected number of policy calls")
    key = {"seed": seed, "task_id": task["id"]}
    return (
        {**key, "random_step": random_step + 1, "arms": arms},
        {**key, **audit}, {**key, **search}, {**key, **probabilities},
    )


def summarize(streams):
    decoding, audit, search, probabilities = (streams[name] for name in RAW_FILES)
    n = len(decoding)
    arms = {}
    for name in ARMS:
        rows = [record["arms"][name] for record in decoding]
        arms[name] = {
            "valid": sum(row["path"]["valid"] for row in rows),
            "endpoint": sum(row["path"]["endpoint"] for row in rows),
            "decisions_swapped": sum(len(row["swaps"]) for row in rows),
            "calls": {key: sum(row["calls"][key] for row in rows) / n for key in rows[0]["calls"]},
        }
    per_step = [{"step": step, "disagreements": 0, "rescued": 0, "harmed": 0, "online_swaps": 0}
                for step in range(1, HORIZON + 1)]
    eligible, matched_expected = 0, 0.0
    for trace, audit_row in zip(decoding, audit, strict=True):
        arms_for_task = trace["arms"]
        base_valid = arms_for_task["base_greedy"]["path"]["valid"]
        candidates = audit_row["alternatives"]
        sparse = arms_for_task["sparse"]
        eligible += bool(candidates)
        if sparse["swaps"]:
            selected = sparse["swaps"][0]
            require(any(candidate["step"] == selected and candidate["path"] == sparse["path"] for candidate in candidates),
                    "Online substitution must match replay at the same original base prefix")
            matched_expected += sum(candidate["path"]["valid"] for candidate in candidates) / len(candidates)
        else:
            matched_expected += int(base_valid)
        for candidate in candidates:
            row = per_step[candidate["step"] - 1]
            modified = candidate["path"]["valid"]
            row["disagreements"] += 1
            row["rescued"] += modified and not base_valid
            row["harmed"] += base_valid and not modified
        for step in sparse["swaps"]:
            per_step[step - 1]["online_swaps"] += 1

    budget_curve = {}
    for budget in map(str, BUDGETS):
        measurements = [row["budgets"][budget] for row in search]
        budget_curve[budget] = {
            "base_tree_valid": sum(row["valid"] for row in measurements),
            "base_tree_mean_verifier_calls": sum(row["calls"]["verifier"] for row in measurements) / n,
            "sampling": {name: sum(row["arms"][name]["independent_sampling"][budget] for row in probabilities) / n
                         for name in ("base", "rl")},
        }
    gain = arms["rl_greedy"]["valid"] - arms["base_greedy"]["valid"]
    return {
        "n": n, "arms": arms, "position_audit": per_step, "audit_eligible": eligible,
        "audit_matched_expected_rate": matched_expected / n,
        "gain_recovered": (arms["sparse"]["valid"] - arms["base_greedy"]["valid"]) / gain if gain > 0 else None,
        "budget_curve": budget_curve,
        "probability": {
            name: {
                "mean_valid_mass": sum(row["arms"][name]["valid_mass"] for row in probabilities) / n,
                "mean_endpoint_mass": sum(row["arms"][name]["endpoint_mass"] for row in probabilities) / n,
                "minimum_valid_mass": min(row["arms"][name]["valid_mass"] for row in probabilities),
                "graphs_with_positive_mass": sum(row["arms"][name]["valid_mass"] > 0 for row in probabilities),
            } for name in ("base", "rl")
        },
    }


def training_summary(checkpoint, tasks):
    training = checkpoint["training"]
    task_lookup = {task["id"]: task for task in tasks}
    steps = training["rl_updates"]
    require(checkpoint["rl_initial"] == checkpoint["base"], "RL did not start from the paired base state")
    for arm in ("base", "rl"):
        require(len(checkpoint[arm]) == len(FEATURES) and all(math.isfinite(w) for w in checkpoint[arm]),
                f"Invalid policy parameters for {arm}")
    require([row["step"] for row in steps] == list(range(1, RL_UPDATES + 1)), "Invalid training step indices")
    for row in steps:
        require(0 <= row["passes"] <= TASK_BATCH * GROUP_SIZE and 0 <= row["mixed_groups"] <= TASK_BATCH,
                "Invalid on-policy training counts")
        if "first_group" in row:
            sample = row["first_group"]
            task = task_lookup[sample["task_id"]]
            require([int(score_path(task, path)["valid"]) for path in sample["actions"]] == sample["rewards"],
                    "Sampled training group disagrees with the terminal verifier")
    return {
        "demonstration_tokens": training["demonstration_tokens"],
        "initial_imitation_loss": training["initial_imitation_loss"],
        "final_imitation_loss": training["final_imitation_loss"],
        "on_policy_trajectories": RL_UPDATES * TASK_BATCH * GROUP_SIZE,
        "first_20_reward": sum(row["passes"] for row in steps[:20]) / (20 * TASK_BATCH * GROUP_SIZE),
        "last_20_reward": sum(row["passes"] for row in steps[-20:]) / (20 * TASK_BATCH * GROUP_SIZE),
        "weight_delta_l2": math.dist(checkpoint["base"], checkpoint["rl"]),
        "two_hop_weight": {arm: checkpoint[arm][FEATURES.index("two_hop")] for arm in ("base", "rl")},
    }


def pilot_summary(tasks, checkpoint):
    training_summary(checkpoint, [task for task in tasks if task["split"] == "train"])
    test = [(task, graph_features(task)) for task in tasks if task["split"] == "held_out"]
    results = []
    for margin in PILOT_MARGINS:
        rows = [greedy(Inference(task, features, checkpoint), "sparse", 0, margin=margin) for task, features in test]
        results.append({"margin": margin, "valid": sum(row["path"]["valid"] for row in rows),
                        "swaps": sum(len(row["swaps"]) for row in rows)})
    best = max(results, key=lambda row: (row["valid"], -row["swaps"], row["margin"]))
    require(best["margin"] == MARGIN and checkpoint["seed"] == PILOT_POLICY_SEED, "Frozen pilot choice differs")
    return {"n": len(test), "thresholds": results, "selected": MARGIN}


def design():
    return {
        "data_seed": DATA_SEED, "train_graphs": TRAIN_TASKS, "held_out_graphs": TEST_TASKS,
        "pilot": {"data_seed": PILOT_DATA_SEED, "policy_seed": PILOT_POLICY_SEED,
                  "train_graphs": PILOT_TRAIN_TASKS, "held_out_graphs": PILOT_TEST_TASKS,
                  "selector": "Highest verified count. For ties prefer fewer actual swaps and then higher threshold."},
        "horizon": HORIZON, "checkpoint_depth": CHECKPOINT_DEPTH, "lanes": LANES, "action_tokens": ["A", "B"],
        "graph": "Ordered binary links between three lanes in successive layers, with fixed random signposts. Keep only graphs with a feasible checkpoint-to-target route. Training and evaluation graph topologies are disjoint.",
        "policy": {"architecture": "Shared linear action scorer followed by an unmasked two-token softmax.",
                   "features": list(FEATURES), "train_dtype": "float32", "readout_dtype": "float64"},
        "base": {"teacher_weights": list(TEACHER), "teacher_rollouts_per_graph": DEMONSTRATIONS,
                 "updates": BASE_UPDATES, "learning_rate": BASE_LR},
        "rl": {"updates": RL_UPDATES, "task_batch": TASK_BATCH, "group_size": GROUP_SIZE, "learning_rate": RL_LR,
               "algorithm": "On-policy REINFORCE with a leave-one-out group reward baseline and one Adam update per batch.",
               "reward": "One if the route visits the prescribed midpoint at its designated depth and reaches the target on the last move. Zero otherwise."},
        "intervention": {"sparse_max_swaps": 1, "rl_margin_threshold": MARGIN,
                         "gate": "Take the first same-prefix disagreement whose RL top-versus-alternative logit margin meets the threshold.",
                         "controls": "Probe RL once at opening or a seeded uniform position. The offline matched-swap control averages over original-base-prefix disagreements only where the online intervention makes one change, and uses the unchanged base outcome otherwise."},
        "compute": {"budgets": list(BUDGETS), "forward_unit": "A next-token logit vector from one model at one prefix.",
                    "search": "Base greedy path first, then best-first expansion by base prefix probability. With both final tokens available, a final-position expansion supplies two verifiable complete candidates.",
                    "sampling": "Exact probability of at least one verified result among independent full trajectories with no shared-prefix cache. Temperature 1.",
                    "verifier": "One terminal check per completed candidate, separate from policy forwards. Search selects a valid candidate when available.",
                    "analytic_path_order": "Lexicographic order of all six-action sequences, A=0 and B=1."},
    }


def evaluate(tasks, checkpoints, pilot_tasks, pilot_checkpoint):
    train_tasks = [task for task in tasks if task["split"] == "train"]
    test_tasks = [task for task in tasks if task["split"] == "held_out"]
    streams = {name: [] for name in RAW_FILES}
    seeds = []
    for checkpoint in checkpoints:
        seed = checkpoint["seed"]
        rows = {name: [] for name in RAW_FILES}
        for task in test_tasks:
            for name, measurement in zip(RAW_FILES, measure_task(seed, task, checkpoint), strict=True):
                rows[name].append(measurement)
        seeds.append({"seed": seed, "training": training_summary(checkpoint, train_tasks), "summary": summarize(rows)})
        for name, records in rows.items():
            streams[name].extend(records)
    example = next((row for row in streams["decoding.jsonl"]
                    if not row["arms"]["base_greedy"]["path"]["valid"] and row["arms"]["sparse"]["path"]["valid"]), None)
    if example:
        task = next(task for task in test_tasks if task["id"] == example["task_id"])
        example = {
            "seed": example["seed"], "task_id": task["id"], "checkpoint": task["checkpoint"], "target": task["target"],
            "swaps": example["arms"]["sparse"]["swaps"],
            "paths": {arm: example["arms"][arm]["path"] for arm in ("base_greedy", "sparse", "rl_greedy")},
        }
    report = {"schema": SCHEMA, "status": "passed", "runtime": environment_metadata(), "design": design(),
              "seeds": seeds, "aggregate": summarize(streams), "pilot": pilot_summary(pilot_tasks, pilot_checkpoint),
              "example": example}
    return report, streams


def main():
    args = parse_cli(__doc__)
    configure_cpu(threads=1)
    task_file = "graphs.json"
    checkpoint_files = [f"seed-{seed}-weights.json" for seed in SEEDS]
    pilot_data_name = "pilot-graphs.json"
    pilot_weight_name = f"pilot-seed-{PILOT_POLICY_SEED}-weights.json"
    input_names = (task_file, *checkpoint_files, pilot_data_name, pilot_weight_name)
    tasks = make_tasks(DATA_SEED, TRAIN_TASKS, TEST_TASKS)
    pilot_tasks = make_tasks(PILOT_DATA_SEED, PILOT_TRAIN_TASKS, PILOT_TEST_TASKS)
    pilot_topologies = {str(task["edges"]) for task in pilot_tasks}
    require(pilot_topologies.isdisjoint(str(task["edges"]) for task in tasks), "Pilot and official graphs must be disjoint")
    if args.verify:
        directory = args.verify
        saved = read_json(directory / "report.json")
        changed_value(saved["snapshots"], {name: identity(directory / name) for name in input_names}, "frozen inputs")
        frozen_tasks = read_json(directory / task_file)
        changed_value(tasks, frozen_tasks, "graph split")
        frozen_pilot_tasks = read_json(directory / pilot_data_name)
        changed_value(pilot_tasks, frozen_pilot_tasks, "pilot graph split")
        checkpoints = [read_json(directory / name) for name in checkpoint_files]
        require([checkpoint["seed"] for checkpoint in checkpoints] == list(SEEDS), "Unexpected checkpoint seeds")
        report, streams = evaluate(frozen_tasks, checkpoints, frozen_pilot_tasks, read_json(directory / pilot_weight_name))
        verify_evidence(directory, saved, report, streams)
        print(f"{SCHEMA}: replay verified for {len(SEEDS)} paired checkpoints and {TEST_TASKS} held-out graphs")
        return

    directory = args.out_dir
    directory.mkdir()
    write_json(directory / task_file, tasks)
    write_json(directory / pilot_data_name, pilot_tasks)
    train_pilot = [task for task in pilot_tasks if task["split"] == "train"]
    write_json(directory / pilot_weight_name, train_pair(PILOT_POLICY_SEED, train_pilot))
    train = [task for task in tasks if task["split"] == "train"]
    for seed, name in zip(SEEDS, checkpoint_files, strict=True):
        write_json(directory / name, train_pair(seed, train))
    checkpoints = [read_json(directory / name) for name in checkpoint_files]
    report, streams = evaluate(read_json(directory / task_file), checkpoints, read_json(directory / pilot_data_name),
                               read_json(directory / pilot_weight_name))
    snapshots = {name: identity(directory / name) for name in input_names}
    save_evidence(directory, report, streams, snapshots)
    print(f"{SCHEMA}: wrote {len(SEEDS)} paired checkpoints and {TEST_TASKS} held-out graphs")


if __name__ == "__main__":
    main()
