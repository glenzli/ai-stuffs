"""Recompute the logical decoder and cache budgets from the pinned config excerpts."""

import argparse
from collections import Counter
from fractions import Fraction
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path


MIB = 1024**2
INPUTS = Path(__file__).with_name("inputs.json")


def glm_rows(config, contexts):
    shared = config["loop_layers"]
    stored = config["loop_prelude_layers"] + shared + config["loop_coda_layers"]
    if stored != config["num_hidden_layers"]:
        raise ValueError("GLM text decoder layer counts disagree")
    loops = config["loop_cycles"]
    extra_banks = (loops - 1) * shared
    rows = {
        "glm-depth": {
            "loops": loops,
            "stored_blocks": stored,
            "block_visits": stored + extra_banks,
        },
    }
    for tokens in contexts:
        prefix = stored * tokens
        window = extra_banks * min(tokens, config["loop_swa_window"])
        rows[f"glm-cache-{tokens}"] = {
            "context_tokens": tokens,
            "base_kv_slots": prefix,
            "extra_window_slots": window,
            "windowed_total_slots": prefix + window,
            "full_retention_slots": prefix + extra_banks * tokens,
        }
    return rows


def dory_rows(config, example):
    pre = config["n_input_layers"]
    core = config["n_recurrent_layers"]
    post = config["n_output_layers"]
    stored = pre + core + post
    layers = config["layer_types"]
    if stored != len(layers) or stored != config["num_hidden_layers"]:
        raise ValueError("Dory layer layout and declared depth disagree")
    repeating = Counter(layers[pre:pre + core])
    fixed = Counter(layers[:pre] + layers[pre + core:])
    maximum = config["loop_conditioning_max_loops"]
    if config["dtype"] != "bfloat16" or example["bytes_per_dory_kv_scalar"] != 2:
        raise ValueError("This example assumes BF16 Dory KV")
    layer_bytes = (2 * config["num_key_value_heads"] * config["head_dim"]
                   * example["bytes_per_dory_kv_scalar"] * example["dory_context_tokens"])
    last_kv_layers = fixed["full_attention"] + repeating["full_attention"]
    rows = {}
    for loops in range(1, maximum + 1):
        kv_layers = fixed["full_attention"] + loops * repeating["full_attention"]
        rows[f"dory-depth-{loops}"] = {
            "loops": loops,
            "stored_sublayers": stored,
            "sublayer_visits": pre + loops * core + post,
            "per_loop_kv_layers": kv_layers,
            "per_loop_kv_mib": f"{kv_layers * layer_bytes / MIB:g}",
            "last_loop_kv_mib": f"{last_kv_layers * layer_bytes / MIB:g}",
            "gdp_layer_states": fixed["linear_attention"] + loops * repeating["linear_attention"],
        }

    schedule = example["dory_mixed_pretrain"]
    override = Fraction(schedule["one_loop_rank_percent"], 100)
    mean_mixed_loops = override + (1 - override) * Fraction(1 + maximum, 2)
    mixed_visits = pre + post + core * mean_mixed_loops
    early = schedule["one_loop_tokens"]
    late = schedule["mixed_loop_tokens"]
    mean_visits = (early * stored + late * mixed_visits) / (early + late)
    rows["dory-pretrain"] = {
        "mean_loops_in_mixed_phase": f"{float(mean_mixed_loops):.2f}",
        "mean_sublayer_visits_across_both_phases": f"{float(mean_visits):.1f}",
        "layer_visit_ratio_to_one_loop": f"{float(mean_visits / stored):.2f}",
    }
    return rows


class AuditTable(HTMLParser):
    """Read the numbered cells of the same audit rows in either edition."""

    def __init__(self):
        super().__init__()
        self.rows = {}
        self.row = None
        self.cell = None

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.row = dict(attrs).get("data-loop-audit")
            if self.row is not None:
                if self.row in self.rows:
                    raise ValueError(f"Repeated audit row: {self.row}")
                self.rows[self.row] = []
        elif tag == "td" and self.row is not None:
            self.cell = []

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)

    def handle_endtag(self, tag):
        if tag == "td" and self.cell is not None:
            self.rows[self.row].append("".join(self.cell).strip().replace(",", ""))
            self.cell = None
        elif tag == "tr":
            self.row = None


def verify_page(path, rows):
    table = AuditTable()
    table.feed(path.read_text(encoding="utf-8"))
    table.close()
    expected = {key: [str(value) for value in row.values()] for key, row in rows.items()}
    for key in sorted(set(expected) | set(table.rows)):
        if table.rows.get(key) != expected.get(key):
            raise ValueError(f"{path}: {key} is {table.rows.get(key)}, expected {expected.get(key)}")


def verify_upstream(path, source):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != source["upstream_sha256"]:
        raise ValueError(f"{path}: upstream config SHA-256 mismatch")
    upstream = json.loads(raw)
    if source["config_root"] is not None:
        upstream = upstream[source["config_root"]]
    for field, value in source["config"].items():
        if upstream[field] != value:
            raise ValueError(f"{path}: input excerpt differs at {field}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--page", type=Path, action="append", default=[], help="Verify a source or built HTML page.")
    parser.add_argument("--upstream", type=Path, nargs=2, metavar=("GLM_CONFIG", "DORY_CONFIG"),
                        help="Verify the two original config files if saved locally.")
    args = parser.parse_args()
    data = json.loads(INPUTS.read_text(encoding="utf-8"))
    glm, dory = (data["models"][name] for name in ("glm", "dory"))
    try:
        if args.upstream:
            for path, source in zip(args.upstream, (glm, dory)):
                verify_upstream(path, source)
        rows = glm_rows(glm["config"], data["example"]["glm_context_tokens"])
        rows.update(dory_rows(dory["config"], data["example"]))
        for page in args.page:
            verify_page(page, rows)
    except (ValueError, OSError, KeyError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
