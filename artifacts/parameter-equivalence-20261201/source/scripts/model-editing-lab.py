"""Replay a CPU rank-one output-head edit on three synthetic decoder snapshots."""

from argparse import ArgumentParser
import hashlib
import importlib.util
from io import BytesIO
import json
import math
from pathlib import Path
import sys

import torch


SCHEMA = "model-editing-v1"
INPUT_SCHEMA = "finetuning-attribution-v1"
CHECKPOINT = "C0F1"
SEEDS = (11, 29, 47)
TARGET = "item-00"
LOGIT_BONUS = 2.0
LOGIT_TOLERANCE = 1e-8
MIN_RELATIVE_RESIDUAL = 1e-8
REPLAY_TOLERANCE = 1e-8
SOURCE_DIR = Path(__file__).resolve().parent
ATTRIBUTION_SOURCE = "finetuning-attribution.py"
INPUT_SOURCES = (ATTRIBUTION_SOURCE, "text_training_core.py", "learning_core.py", "framework-requirements.txt")
ARMS = ("unedited", "unconstrained", "exact_protection")
SPLITS = ("recall", "paraphrase", "unseen_pair")
GROUPS = tuple(f"{role}_{split}" for split in SPLITS for role in ("target", "other"))
SCORES = ("content", "format", "exact", "eos", "unchanged")
RAW_FILES = ("evaluation.jsonl", "readouts.jsonl", "edits.jsonl")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def describe(data):
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def load_attribution(report):
    sources = {f"scripts/{name}": describe((SOURCE_DIR / name).read_bytes())["sha256"] for name in INPUT_SOURCES}
    require(sources == report["sources_sha256"], "Attribution source snapshot differs from the input report")
    spec = importlib.util.spec_from_file_location("finetuning_attribution", SOURCE_DIR / ATTRIBUTION_SOURCE)
    lab = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = lab
    spec.loader.exec_module(lab)
    producer = Path(__file__).resolve()
    return lab, {**sources, f"scripts/{producer.name}": lab.file_sha(producer)}


def load_inputs(directory):
    report_bytes = (directory / "report.json").read_bytes()
    report = json.loads(report_bytes)
    require(report["schema"] == INPUT_SCHEMA and report["status"] == "passed" and report["run_mode"] == "full",
            "Expected a passed full fine-tuning attribution report")
    lab, sources = load_attribution(report)
    require(lab.digest(report["design"]) == lab.digest(lab.design(SEEDS, lab.BASE_EPOCHS, lab.SFT_EPOCHS)),
            "The input report does not use the full frozen attribution protocol")
    dataset_bytes = (directory / "datasets.json").read_bytes()
    datasets = json.loads(dataset_bytes)
    dataset_info = {**describe(dataset_bytes), "records": len(datasets)}
    require(dataset_info == report["raw_files"]["datasets.json"], "Input datasets differ from the attribution report")
    require([row["seed"] for row in report["seeds"]] == [row["seed"] for row in datasets] == list(SEEDS),
            "Expected the three attribution seeds in their frozen order")
    inputs = {"id": "finetuning-attribution", "schema": INPUT_SCHEMA, "checkpoint": CHECKPOINT,
              "files": {"report.json": describe(report_bytes), "datasets.json": dataset_info}}
    return lab, sources, inputs, report, datasets


def load_model(lab, directory, seed_result):
    relative = lab.checkpoint_path(seed_result["seed"], CHECKPOINT)
    entry = seed_result["checkpoints"][CHECKPOINT]
    checkpoint_bytes = (directory / relative).read_bytes()
    require(entry["path"] == relative and describe(checkpoint_bytes) == {key: entry[key] for key in ("bytes", "sha256")},
            f"Checkpoint file identity differs for {relative}")
    state = torch.load(BytesIO(checkpoint_bytes), map_location="cpu", weights_only=True)
    training = seed_result["cells"][CHECKPOINT]["training"]
    require(len(state) == entry["tensor_count"] and lab.state_sha(state) == entry["state_sha256"] == training["state_sha256"],
            f"Checkpoint tensor identity differs for {relative}")
    model = lab.text_training_core.make_model(0, lab.MODEL_CONFIG)
    model.load_state_dict(state, strict=True)
    require(lab.state_sha(model.state_dict()) == entry["state_sha256"], f"Strict loading changed tensor values or dtypes for {relative}")
    return model.double().eval(), entry


def design(lab):
    return {
        "seeds": list(SEEDS), "checkpoint": CHECKPOINT, "model": lab.MODEL_CONFIG, "vocabulary": list(lab.VOCAB),
        "target": TARGET, "edited_parameter": "head.weight", "chosen_logit_bonus": LOGIT_BONUS,
        "target_logit": "Set the revised code's logit to the largest unedited logit plus the chosen bonus at the target key.",
        "arms": {
            "unedited": "Original decoder weights converted from float32 to float64 before evaluation.",
            "unconstrained": "Minimum Frobenius norm rank-one update with the prescribed change at the target key.",
            "exact_protection": "Minimum Frobenius norm rank-one update with the same target change and zero change on the other original keys.",
        },
        "keys": "Final normalized states immediately before the linear head, at the teacher-forced revised prefix on the 24 original recall prompts.",
        "update": "Only the row for the target's revised code is edited. The update is the outer product of a vector with the required logit increase in that row and the right factor q. The right factor is k/(k^T k) for the unconstrained edit and r/(r^T r) for exact protection, where r is the residual of k after projecting onto the protected row space.",
        "basis": "Economy SVD of the matrix with one protected key per row. Retain singular values above float64 epsilon times the larger matrix dimension times the maximum singular value.",
        "minimum_relative_residual": MIN_RELATIVE_RESIDUAL,
        "logit_tolerance": LOGIT_TOLERANCE, "replay_float_tolerance": REPLAY_TOLERANCE,
        "evaluation": {
            "decoding": "Unmasked greedy continuation from each whole prompt, up to five emitted tokens, stopping at EOS.",
            "splits": {
                "recall": "Original singleton prompts seen in base training and SFT.",
                "paraphrase": "Alternate wording seen in base training and held out of SFT.",
                "unseen_pair": "Pairs of entities absent from base training and SFT in either order.",
            },
            "groups": list(GROUPS),
            "desired_mapping": "The target takes its saved revised code. All other entities keep their original codes. Every prompt uses the revised record wrapper.",
            "content": "All recognized code tokens match the desired codes in order.",
            "format": "The revised wrapper, valid code slots, the singleton sentinel when required, and an EOS in the fifth position.",
            "exact": "Content and format are both correct.",
            "eos": "The continuation ends in EOS within five tokens.",
            "unchanged": "The entire continuation matches the unedited output.",
        },
    }


def directions(keys, target_index):
    target = keys[target_index]
    protected = torch.cat((keys[:target_index], keys[target_index + 1:]))
    _, singular_values, right_vectors = torch.linalg.svd(protected, full_matrices=False)
    tolerance = torch.finfo(keys.dtype).eps * max(protected.shape) * singular_values[0]
    basis = right_vectors[singular_values > tolerance]
    residual = target - basis.T @ (basis @ target)
    target_norm = float(target.norm())
    residual_norm = float(residual.norm())
    require(target_norm > 0 and residual_norm > MIN_RELATIVE_RESIDUAL * target_norm,
            "The target key is zero or too close to the protected row space")
    geometry = {"protected_key_count": len(protected), "protected_key_rank": len(basis),
                "protected_singular_values": singular_values.tolist(), "svd_rank_tolerance": float(tolerance),
                "target_key_norm": target_norm, "target_residual_norm": residual_norm,
                "relative_residual_norm": residual_norm / target_norm}
    return {"unconstrained": target / target.dot(target), "exact_protection": residual / residual.dot(residual)}, geometry


def free_generations(lab, seed, arm, model, probes, legacy, intended, reference):
    rows = []
    for split in SPLITS:
        prompts = probes[split]
        for prompt, output in zip(prompts, lab.generate(model, prompts), strict=True):
            target_position = prompt.entities.index(TARGET) + 1 if TARGET in prompt.entities else None
            legacy_codes, desired_codes = lab.target_codes(prompt, legacy), lab.target_codes(prompt, intended)
            scores = lab.score(output, legacy_codes, desired_codes)
            rows.append({
                "seed": seed, "arm": arm, "split": split, "group": f"{'target' if target_position else 'other'}_{split}",
                "probe_id": prompt.id, "prompt": list(prompt.tokens), "entities": list(prompt.entities),
                "target_position": target_position, "legacy_codes": list(legacy_codes),
                "desired_output": list(lab.completion(desired_codes, "revised")), "output": output,
                "scores": {"content": scores["revised_content"], "format": scores["revised_format"],
                           "exact": scores["exact_C1F1"], "eos": output[-1:] == ["<EOS>"],
                           "unchanged": reference is None or reference[prompt.id] == output},
            })
    return rows


def summarize_evaluation(rows):
    grouped = {(arm, group): [] for arm in ARMS for group in GROUPS}
    for row in rows:
        grouped[row["arm"], row["group"]].append(row["scores"])
    summary = {arm: {} for arm in ARMS}
    for (arm, group), scores in grouped.items():
        counts = {name: sum(score[name] for score in scores) for name in SCORES}
        summary[arm][group] = {"n": len(scores), **{
            name: {"correct": correct, "rate": correct / len(scores)} for name, correct in counts.items()
        }}
    return summary


def target_readout(lab, logits, old_id, new_id):
    competitors = torch.cat((logits[:new_id], logits[new_id + 1:]))
    return {"top_token": lab.VOCAB[int(logits.argmax())], "legacy_code_logit": float(logits[old_id]),
            "new_code_logit": float(logits[new_id]), "new_code_margin": float(logits[new_id] - competitors.max())}


@torch.no_grad()
def measure_seed(lab, model, data, probes):
    seed = data["seed"]
    legacy, revised = data["legacy_facts"], data["revised_facts"]
    old_code, new_code = legacy[TARGET], revised[TARGET]
    old_id, new_id = lab.TOKEN[old_code], lab.TOKEN[new_code]
    intended = {**legacy, TARGET: new_code}
    original_prompts = probes["recall"]
    target_index = next(i for i, prompt in enumerate(original_prompts) if prompt.entities == (TARGET,))
    protected_indices = [i for i in range(len(original_prompts)) if i != target_index]
    prefix = lab.PROTOCOLS["revised"][0]
    forced_tokens = [list(prompt.tokens) + [prefix] for prompt in original_prompts]
    forced_input = torch.tensor([[lab.TOKEN[token] for token in tokens] for tokens in forced_tokens], dtype=torch.long)
    keys = model.hidden(forced_input)[:, -1]
    logits = {"unedited": model(forced_input)[:, -1]}
    baseline = logits["unedited"]
    baseline_target = baseline[target_index]
    require(int(baseline_target.argmax()) == old_id and old_id != new_id, "Target baseline must predict its original code")
    target_logit_goal = float(baseline_target.max()) + LOGIT_BONUS
    logit_shift = target_logit_goal - float(baseline_target[new_id])
    right_factors, geometry = directions(keys, target_index)
    geometry["protected_probe_ids"] = [original_prompts[i].id for i in protected_indices]
    evaluation = free_generations(lab, seed, "unedited", model, probes, legacy, intended, None)
    reference = {row["probe_id"]: row["output"] for row in evaluation}
    edited_row = model.head.weight[new_id]
    original_row = edited_row.clone()
    original_state_sha = lab.state_sha(model.state_dict())
    factors = []
    edits = {}
    for arm, q in right_factors.items():
        row_update = logit_shift * q
        try:
            edited_row.copy_(original_row + row_update)
            logits[arm] = model(forced_input)[:, -1]
            values = logits[arm]
            target_error = abs(float(values[target_index, new_id]) - target_logit_goal)
            protected_error = float((values[protected_indices] - baseline[protected_indices]).abs().max())
            require(target_error <= LOGIT_TOLERANCE and int(values[target_index].argmax()) == new_id,
                    f"Seed {seed} {arm} edit missed the prescribed target logit")
            if arm == "exact_protection":
                require(protected_error <= LOGIT_TOLERANCE, f"Seed {seed} exact protection changed a designated logit")
            evaluation.extend(free_generations(lab, seed, arm, model, probes, legacy, intended, reference))
        finally:
            edited_row.copy_(original_row)
        edits[arm] = {"delta_weight_frobenius": float(row_update.norm()), "target_abs_error": target_error,
                      "target_direction_dot": float(keys[target_index].dot(q)),
                      "protected_max_abs_direction_dot": float((keys[protected_indices] @ q).abs().max()),
                      "protected_max_abs_logit_change": protected_error}
        factors.append({"seed": seed, "arm": arm, "parameter": "head.weight", "row_index": new_id,
                        "row_token": new_code, "left_factor_value": logit_shift, "right_factor": q.tolist()})
    for edit in edits.values():
        edit["frobenius_ratio_to_unconstrained"] = edit["delta_weight_frobenius"] / edits["unconstrained"]["delta_weight_frobenius"]
    require(math.isclose(edits["exact_protection"]["frobenius_ratio_to_unconstrained"],
                         1 / geometry["relative_residual_norm"], rel_tol=REPLAY_TOLERANCE),
            "Update norm ratio disagrees with the target projection geometry")
    restored_state_sha = lab.state_sha(model.state_dict())
    restored_error = float((model(forced_input)[:, -1] - baseline).abs().max())
    require(restored_state_sha == original_state_sha and restored_error == 0, "Weight restore did not recover the unedited decoder")
    readouts = [
        {"seed": seed, "probe_id": prompt.id, "entity": prompt.entities[0], "target": i == target_index,
         "input_tokens": forced_tokens[i], "key": keys[i].tolist(), "logits": {arm: values[i].tolist() for arm, values in logits.items()}}
        for i, prompt in enumerate(original_prompts)
    ]
    result = {"seed": seed,
              "target": {"entity": TARGET, "probe_id": original_prompts[target_index].id,
                         "legacy_code": old_code, "new_code": new_code, "goal_logit": target_logit_goal,
                         "readouts": {arm: target_readout(lab, values[target_index], old_id, new_id) for arm, values in logits.items()}},
              "key_geometry": geometry, "edits": edits, "evaluation": summarize_evaluation(evaluation),
              "restoration": {"unedited_state_sha256": original_state_sha, "restored_state_sha256": restored_state_sha,
                              "max_abs_teacher_forced_logit_change": restored_error}}
    return result, (evaluation, readouts, factors)


def aggregate(results, evaluation):
    edit_metrics = ("delta_weight_frobenius", "frobenius_ratio_to_unconstrained", "protected_max_abs_logit_change", "target_abs_error")
    edits = {}
    for arm in ARMS[1:]:
        edits[arm] = {}
        for metric in edit_metrics:
            values = [row["edits"][arm][metric] for row in results]
            edits[arm][metric] = {"min": min(values), "max": max(values)}
    return {"evaluation": summarize_evaluation(evaluation), "edits": edits}


def measure(input_dir):
    lab, sources, inputs, prior, datasets = load_inputs(input_dir)
    lab.learning_core.configure_cpu(1)
    results = []
    evidence = {name: [] for name in RAW_FILES}
    for record, data in zip(prior["seeds"], datasets, strict=True):
        _, _, probes, _ = lab.verify_partitions(data)
        model, checkpoint = load_model(lab, input_dir, record)
        require(sum(parameter.numel() for parameter in model.parameters()) == prior["parameter_count"], "Input model size differs")
        inputs["files"][checkpoint["path"]] = checkpoint
        result, rows = measure_seed(lab, model, data, probes)
        results.append(result)
        for name, records in zip(RAW_FILES, rows, strict=True):
            evidence[name].extend(records)
    report = {"schema": SCHEMA, "status": "passed", "runtime": {**lab.learning_core.environment_metadata(), "dtype": "float64"},
              "design": design(lab), "parameter_count": prior["parameter_count"], "inputs": inputs, "sources_sha256": sources,
              "seeds": results, "aggregate": aggregate(results, evidence["evaluation.jsonl"])}
    return lab, report, evidence


def run(input_dir, directory):
    lab, report, evidence = measure(input_dir)
    directory.mkdir(parents=True, exist_ok=False)
    report["raw_files"] = {}
    for name, rows in evidence.items():
        path = directory / name
        lab.write_rows(path, rows)
        report["raw_files"][name] = lab.file_metadata(path, len(rows))
    lab.write_json(directory / "report.json", report)


def compare(saved, replayed, label):
    require(type(saved) is type(replayed), f"Replay type mismatch at {label}")
    if isinstance(saved, dict):
        require(saved.keys() == replayed.keys(), f"Replay fields differ at {label}")
        for key in replayed:
            compare(saved[key], replayed[key], f"{label}.{key}")
    elif isinstance(saved, list):
        require(len(saved) == len(replayed), f"Replay record count differs at {label}")
        for i, (old, new) in enumerate(zip(saved, replayed)):
            compare(old, new, f"{label}[{i}]")
    elif isinstance(saved, float):
        require(math.isclose(saved, replayed, rel_tol=REPLAY_TOLERANCE, abs_tol=REPLAY_TOLERANCE), f"Replay value differs at {label}")
    else:
        require(saved == replayed, f"Replay value differs at {label}")


def verify(input_dir, directory):
    saved = json.loads((directory / "report.json").read_bytes())
    _, replayed, evidence = measure(input_dir)
    files = saved.pop("raw_files")
    require(set(files) == set(RAW_FILES), "Observed files differ from the experiment design")
    runtime = saved.pop("runtime")
    current_runtime = replayed.pop("runtime")
    require(runtime.keys() == current_runtime.keys(), "Runtime metadata fields differ")
    for key in ("device", "dtype", "threads", "deterministic_algorithms"):
        compare(runtime[key], current_runtime[key], f"runtime.{key}")
    compare(saved, replayed, "report")
    for name, rows in evidence.items():
        path = directory / name
        raw = path.read_bytes()
        require({**describe(raw), "records": len(rows)} == files[name], f"Raw file identity differs for {name}")
        compare([json.loads(line) for line in raw.splitlines()], rows, name)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True, help="Directory with the frozen attribution report, datasets, and checkpoints")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out-dir", type=Path, help="Fresh directory for a new run and its raw evidence")
    mode.add_argument("--verify", type=Path, help="Regenerate all measurements and compare against a completed run")
    args = parser.parse_args()
    if args.verify:
        verify(args.input_dir, args.verify)
        print(f"Verified {args.verify} against the original checkpoint inputs")
    else:
        run(args.input_dir, args.out_dir)
        print(f"Wrote {args.out_dir}")
