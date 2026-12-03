"""Train a square-activation modular-addition MLP and replay its Fourier evidence."""

import numpy as np
import torch
from torch.nn import functional as F

from learning_core import configure_cpu, environment_metadata
from mechanism_lab import identity, parse_cli, read_json, require, save_evidence, verify_evidence


SCHEMA = "grokking-v1"
SEEDS = (11, 29, 47)
MODULUS, WIDTH, TRAIN_SIZE = 31, 96, 528
LEARNING_RATE, WEIGHT_DECAY, INITIAL_STD = 0.01, 1.0, 0.2
STEPS = (0, 25, 50, 100, 200, 300, 400, 500, 600, 800, 1000, *range(1200, 12001, 300))
MODE_COUNT = 5
ARRAY_SHAPES = ((MODULUS, WIDTH), (MODULUS, WIDTH), (WIDTH, MODULUS))
ARMS = ("full", "drop_strong_modes", "drop_weak_modes", "keep_strong_modes", "without_cross_term")
PAIR_IDS = np.arange(MODULUS ** 2)
LEFT, RIGHT = PAIR_IDS // MODULUS, PAIR_IDS % MODULUS
TARGETS = (LEFT + RIGHT) % MODULUS
RESIDUE = (TARGETS[:, None] - np.arange(MODULUS)[None, :]) % MODULUS


def initialize(seed):
    rng = torch.Generator().manual_seed(seed)
    order = torch.randperm(MODULUS ** 2, generator=rng)
    params = [torch.nn.Parameter(torch.randn(shape, generator=rng) * INITIAL_STD) for shape in ARRAY_SHAPES]
    return order[:TRAIN_SIZE], order[TRAIN_SIZE:], params


def train(seed, path):
    train_ids, _, params = initialize(seed)
    u, v, w = params
    a, b = train_ids // MODULUS, train_ids % MODULUS
    targets = (a + b) % MODULUS
    optimizer = torch.optim.AdamW(params, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY, foreach=False)
    snapshots = {name: [] for name in ("u", "v", "w")}
    selected = set(STEPS)
    for step in range(STEPS[-1] + 1):
        if step in selected:
            for name, param in zip(snapshots, params, strict=True):
                snapshots[name].append(param.detach().numpy().copy())
        if step == STEPS[-1]:
            break
        optimizer.zero_grad(set_to_none=True)
        F.cross_entropy((u[a] + v[b]).square() @ w, targets).backward()
        optimizer.step()
    with path.open("xb") as file:
        np.savez_compressed(file, steps=np.array(STEPS), **snapshots)


def predict(arrays, cross_term=True):
    u, v, w = arrays
    left, right = u[LEFT], v[RIGHT]
    hidden = np.square(left + right) if cross_term else np.square(left) + np.square(right)
    return hidden @ w


def split_metrics(logits, selected):
    chosen, labels = logits[selected], TARGETS[selected]
    centered = chosen - chosen.max(axis=1, keepdims=True)
    loss = np.log(np.exp(centered).sum(axis=1)) - centered[np.arange(len(selected)), labels]
    return {"hits": int((chosen.argmax(axis=1) == labels).sum()), "n": len(selected), "ce": float(loss.mean())}


def projection(logits, arrays):
    centered = logits - logits.mean(axis=1, keepdims=True)
    residue_mean = np.bincount(RESIDUE.ravel(), weights=centered.ravel()) / len(PAIR_IDS)
    observed = np.fft.fft(residue_mean, norm="forward")
    u, v, w = arrays
    u_hat = np.fft.fft(u, axis=0, norm="forward")
    v_hat = np.fft.fft(v, axis=0, norm="forward")
    w_hat = np.fft.fft(w, axis=1, norm="forward")
    negative = (-np.arange(MODULUS)) % MODULUS
    from_weights = 2 * np.sum(u_hat * v_hat * w_hat[:, negative].T, axis=1)
    # Per-input centering discards the DC component of the projection.
    from_weights[0] = 0
    error = float(np.abs(observed - from_weights).max())
    require(error < 1e-8, "Fourier projection from logits disagrees with the contraction of actual trained weights")
    share = float(len(PAIR_IDS) * np.square(residue_mean).sum() / np.square(centered).sum())
    return {"energy_share": share, "max_weight_identity_error": error,
            "amplitudes": np.abs(observed[1:MODULUS // 2 + 1]).tolist()}


def filter_modes(table, remove):
    coefficients = np.fft.rfft(table, axis=0)
    coefficients[remove] = 0
    return np.fft.irfft(coefficients, n=MODULUS, axis=0)


def interventions(arrays, amplitudes):
    u, v, w = arrays
    ordered = sorted(range(1, MODULUS // 2 + 1), key=lambda frequency: (-amplitudes[frequency - 1], frequency))
    strong, weak = sorted(ordered[:MODE_COUNT]), sorted(ordered[-MODE_COUNT:])
    drop_for_each = {"drop_strong_modes": strong, "drop_weak_modes": weak, "keep_strong_modes": sorted(ordered[MODE_COUNT:])}
    logits = {"full": predict(arrays)}
    for arm, removed in drop_for_each.items():
        logits[arm] = predict((filter_modes(u, removed), filter_modes(v, removed), w))
    logits["without_cross_term"] = predict(arrays, cross_term=False)
    return strong, weak, logits


def evaluate(seed, path):
    train_ids, test_ids, _ = initialize(seed)
    train_ids, test_ids = train_ids.numpy(), test_ids.numpy()
    with np.load(path, allow_pickle=False) as saved:
        require(set(saved.files) == {"steps", "u", "v", "w"} and saved["steps"].tolist() == list(STEPS),
                "Unexpected snapshot schedule")
        checkpoints = [saved[name] for name in ("u", "v", "w")]
    for tensor, shape in zip(checkpoints, ARRAY_SHAPES, strict=True):
        require(tensor.shape == (len(STEPS), *shape) and tensor.dtype == np.float32, "Invalid training snapshot shape or dtype")
    curve = []
    for index, step in enumerate(STEPS):
        arrays = [tensor[index].astype(np.float64) for tensor in checkpoints]
        logits = predict(arrays)
        curve.append({"step": step, "train": split_metrics(logits, train_ids), "test": split_metrics(logits, test_ids),
                      "fourier": projection(logits, arrays)})
    final = [tensor[-1].astype(np.float64) for tensor in checkpoints]
    strong, weak, logits = interventions(final, curve[-1]["fourier"]["amplitudes"])
    effects = [{"arm": arm, "train": split_metrics(scores, train_ids), "test": split_metrics(scores, test_ids)}
               for arm, scores in logits.items()]
    predictions = {arm: values.argmax(axis=1).tolist() for arm, values in logits.items()}
    train_set = set(train_ids.tolist())
    rows = [{"seed": seed, "a": int(a), "b": int(b), "target": int(y), "split": "train" if index in train_set else "test",
             "predicted": {arm: values[index] for arm, values in predictions.items()}}
            for index, (a, b, y) in enumerate(zip(LEFT, RIGHT, TARGETS, strict=True))]
    return {"seed": seed, "curve": curve, "strong_modes": strong, "weak_modes": weak, "interventions": effects}, rows


def measure(directory, train_new, snapshots):
    seeds, curves, predictions = [], [], []
    expected_names = {f"checkpoints/seed-{seed}.npz" for seed in SEEDS}
    if not train_new:
        require(set(snapshots) == expected_names, "Unexpected grokking checkpoint set")
    for seed in SEEDS:
        relative = f"checkpoints/seed-{seed}.npz"
        path = directory / relative
        if train_new:
            train(seed, path)
            snapshots[relative] = identity(path)
        else:
            require(identity(path) == snapshots[relative], f"Checkpoint identity differs for {relative}")
        measured, rows = evaluate(seed, path)
        predictions.extend(rows)
        curves.extend({"seed": seed, **point} for point in measured["curve"])
        seeds.append(measured)
    report = {
        "schema": SCHEMA, "status": "passed",
        "runtime": {**environment_metadata(), "dtype": "float32 train / float64 eval"},
        "design": {"modulus": MODULUS, "width": WIDTH, "train_size": TRAIN_SIZE, "test_size": MODULUS ** 2 - TRAIN_SIZE,
                   "learning_rate": LEARNING_RATE, "weight_decay": WEIGHT_DECAY, "initial_std": INITIAL_STD,
                   "optimizer": "full-batch AdamW", "loss": "cross entropy", "steps": list(STEPS), "seeds": list(SEEDS),
                   "arms": list(ARMS), "mode_count": MODE_COUNT,
                   "projection": "Mean centered logits for each a+b-c residue, with a full Cartesian-product measure.",
                   "ablation": "Filter paired positive and negative Fourier modes in U and V only; retain DC and all of W."},
        "seeds": seeds,
    }
    return report, {"curve.jsonl": curves, "final-predictions.jsonl": predictions}


if __name__ == "__main__":
    args = parse_cli(__doc__)
    configure_cpu(1)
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
