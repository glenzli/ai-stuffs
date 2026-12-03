"""Evidence writing and replay checks shared by the three CPU mechanism labs."""

from argparse import ArgumentParser
import hashlib
import json
import math
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def identity(path):
    data = path.read_bytes()
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def read_json(path):
    return json.loads(path.read_bytes())


def write_json(path, value):
    with path.open("x", encoding="utf-8") as file:
        file.write(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n")


def write_rows(directory, name, rows):
    path = directory / name
    with path.open("x", encoding="utf-8") as file:
        for row in rows:
            file.write(encode(row) + "\n")
    return {**identity(path), "records": len(rows)}


def changed_value(expected, actual, name, tolerance=1e-8):
    require(type(expected) is type(actual), f"Replay type differs at {name}")
    if isinstance(expected, dict):
        require(expected.keys() == actual.keys(), f"Replay fields differ at {name}")
        for key in expected:
            changed_value(expected[key], actual[key], f"{name}.{key}", tolerance)
    elif isinstance(expected, list):
        require(len(expected) == len(actual), f"Replay length differs at {name}")
        for index, (left, right) in enumerate(zip(expected, actual, strict=True)):
            changed_value(left, right, f"{name}[{index}]", tolerance)
    elif isinstance(expected, float):
        require(math.isclose(expected, actual, rel_tol=tolerance, abs_tol=tolerance),
                f"Replay value differs at {name}")
    else:
        require(expected == actual, f"Replay value differs at {name}")


def save_evidence(directory, report, streams, snapshots=None):
    report["snapshots"] = snapshots or {}
    report["raw_files"] = {name: write_rows(directory, name, rows) for name, rows in streams.items()}
    write_json(directory / "report.json", report)


def verify_evidence(directory, saved, report, streams):
    fields = {key: value for key, value in saved.items() if key not in ("raw_files", "snapshots", "runtime")}
    current = {key: value for key, value in report.items() if key != "runtime"}
    changed_value(fields, current, "report")
    for key in ("device", "dtype", "threads", "deterministic_algorithms"):
        changed_value(saved["runtime"][key], report["runtime"][key], f"runtime.{key}")
    require(set(saved["raw_files"]) == set(streams), "Unexpected set of raw evidence files")
    for name, rows in streams.items():
        path = directory / name
        changed_value(saved["raw_files"][name], {**identity(path), "records": len(rows)}, name)
        changed_value([json.loads(line) for line in path.read_bytes().splitlines()], rows, name)


def parse_cli(description, input_dir=False):
    parser = ArgumentParser(description=description)
    if input_dir:
        parser.add_argument("--input-dir", type=Path, required=True, help="Frozen upstream inputs")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out-dir", type=Path, help="Fresh evidence directory")
    mode.add_argument("--verify", type=Path, help="Replay observations from frozen inputs or snapshots")
    return parser.parse_args()
