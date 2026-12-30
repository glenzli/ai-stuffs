import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { parseArgs } from "node:util";
import { parse } from "parse5";

const { values: { "with-pytorch": withPytorch } } = parseArgs({
  options: { "with-pytorch": { type: "boolean" } },
});
const frameworkPython = ".venv-framework/bin/python";

// The original checkers verify their fixed inputs and the authored page. Compare
// the same marked readouts with both rendered editions after they pass.
const checks = [
  ["scripts/check-streaming-resume.py", "data-tokenizer", "stream-case"],
  ["docs/evidence/loss-mixture/check.py", "training-failures", "loss-mixture loss-readout"],
  ["scripts/check-qsa-indexer.py", "architecture-variants", "qsa-value"],
  ["docs/evidence/moe-capacity/check.py", "architecture-variants", "moe-capacity moe-expected moe-expected-rate moe-switch-table moe-switch-threshold moe-threshold-time-gain moe-throughput-gain"],
  ["scripts/check-deletion-tuning.py", "posttraining", "deletion-bytes deletion-method", frameworkPython],
  ["scripts/check-dpo-displacement.py", "posttraining-deep", "dpo-displacement"],
  ["docs/evidence/distillation-tail/check.py", "distillation-data", "distill-tail-case"],
  ["scripts/check-reward-selection.py", "model-evaluation", "reward-selection selection-n"],
  ["scripts/check-split-overlap.py", "model-evaluation", "overlap-method"],
  ["scripts/check-zero-failure.py", "model-evaluation", "zero-design zero-n"],
  ["docs/evidence/eval-budget/check.py", "paired-evaluation", "pe-budget"],
  ["docs/evidence/pass-at-k/check.py", "model-evaluation", "pass-case pass-order"],
  ["docs/evidence/release-decision/check.py", "model-evaluation", "release-case release-window release-retrieval"],
  ["docs/evidence/conformal-coverage/check.py", "uncertainty-calibration", "conformal-case"],
  ["scripts/check-elastic-resume.py", "training-systems-deep", "resume-arm", frameworkPython],
  ["docs/evidence/checkpoint-placement/check.py", "activation-checkpointing", "checkpoint-plan"],
  ["scripts/check-lifetime-flops.py", "scaling-laws", "lifetime-case lifetime-readout"],
  ["docs/evidence/data-reuse/check.py", "scaling-laws", "reuse-case reuse-readout"],
  ["scripts/check-serving-load.py", "performance-analysis", "serving-load"],
  ["docs/evidence/prefill-stalls/check.py", "inference-engine", "prefill-case prefill-readout sarathi"],
  ["scripts/check-distserve-slo.py", "performance-analysis", "distserve-rate distserve-readout"],
  ["docs/evidence/kv-prefix-tail/check.py", "inference-engine", "kv-tail-block-size kv-tail-example"],
  ["docs/evidence/kv-cache-quantization/check.py", "efficient-inference", "kivipaper kv-axes kv-bytes"],
  ["docs/evidence/rag-evidence-chain/check.py", "retrieval-project", "rag-chain rag-packing-budget"],
  ["docs/evidence/grammar-conditioning/check.py", "decoding-algorithms", "grammar-acceptance grammar-given grammar-path"],
  ["docs/evidence/cfg-marginals/check.py", "generation-mechanisms", "cfg-marginals cfg-ode-variance"],
  ["docs/evidence/flow-matching/check.py", "generation-mechanisms", "flow-matching"],
];

function run(program, args, { showOutput = false } = {}) {
  const result = spawnSync(program, args, {
    encoding: "utf8",
    env: { ...process.env, PYTHONOPTIMIZE: "0" },
    stdio: showOutput ? "inherit" : ["ignore", "pipe", "pipe"],
  });
  if (result.error || result.status !== 0) {
    const message = result.error?.message ?? `exit ${result.status ?? result.signal}`;
    const output = [result.stdout?.trim(), result.stderr?.trim()].filter(Boolean).join("\n");
    throw new Error([`${program} ${args.join(" ")} failed (${message})`, output].filter(Boolean).join("\n"));
  }
  return result.stdout;
}

function* elements(node) {
  if (node.tagName) yield node;
  for (const child of node.childNodes ?? []) yield* elements(child);
}

function textContent(node) {
  if (node.nodeName === "#text") return node.value;
  if (node.attrs?.some(({ name }) => name === "data-math")) return "";
  return (node.childNodes ?? []).map(textContent).join("");
}

function numericReadout(node) {
  const content = textContent(node).trim().replaceAll("−", "-");
  if (content === "—") return ["—"];
  return (content.match(/(?:[<>≤≥]=?\s*)?[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:e[+-]?\d+)?\s*%?/gi) ?? [])
    .map(value => value.replace(/[\s,]/g, ""));
}

function readout(node) {
  if (node.tagName === "table") {
    return (node.childNodes ?? []).filter(child => child.tagName === "tbody")
      .flatMap(body => body.childNodes.filter(child => child.tagName === "tr").map(readout));
  }
  if (node.tagName === "tr") {
    return node.childNodes.filter(child => child.tagName === "td" || child.tagName === "th").map(numericReadout);
  }
  return numericReadout(node);
}

const htmlFiles = new Map();
function markedReadouts(file, key) {
  if (!htmlFiles.has(file)) htmlFiles.set(file, [...elements(parse(readFileSync(file, "utf8")))]);
  const readouts = [];
  for (const node of htmlFiles.get(file)) {
    const marker = node.attrs.find(({ name }) => name === `data-${key}`);
    if (marker) readouts.push([marker.value, readout(node)]);
  }
  assert.ok(readouts.length, `${file}: no readouts marked data-${key}`);
  return readouts;
}

for (const [script, slug, markers, interpreter] of checks) {
  if (!interpreter || withPytorch) run(interpreter ?? "python3", ["-B", script]);
  for (const key of markers.split(" ")) {
    const expected = markedReadouts(`src/content/${slug}.html`, key);
    for (const prefix of ["dist/", "dist/en/"]) {
      const file = `${prefix}${slug}.html`;
      assert.deepEqual(markedReadouts(file, key), expected, `${file}: data-${key} differs from the source`);
    }
  }
  console.log(`OK ${script}${interpreter && !withPytorch ? " (page readouts; PyTorch replay optional)" : ""}`);
}

const downloadableChecks = [
  ["loop-depth", "inputs.json", ["--page", "dist/architecture-variants.html", "--page", "dist/en/architecture-variants.html"]],
  ["2026-12-methods", "inputs.json", ["--dist", "dist"]],
  ["2026-12-structures", "inputs.json", ["--dist", "dist"]],
  ["2026-12-runtime-cases", "inputs.json",
    ["--repo", ".", "--dist", "dist", ...(withPytorch ? ["--replay-lookup"] : [])],
    withPytorch ? frameworkPython : "python3"],
  ["serving-replay", "report.json", ["--repo", ".", "--dist", "dist", ...(withPytorch ? ["--replay", frameworkPython] : [])]],
];
for (const [name, dataFile, args, interpreter = "python3"] of downloadableChecks) {
  const dir = `docs/evidence/${name}`;
  const output = run(interpreter, ["-B", `${dir}/check.py`, ...args]);
  for (const file of ["check.py", dataFile]) {
    const download = `dist/assets/evidence/${name}/${file}`;
    assert.ok(readFileSync(download).equals(readFileSync(`${dir}/${file}`)), `${download} differs from the source`);
  }
  if (name === "serving-replay" && withPytorch) console.log(output.split("\n{")[0]);
  console.log(`OK ${name} (both editions and downloads)`);
}

run(process.execPath, ["--test", ...["reading", "locales", "editorial-alignment", "section-search", "math"].map(name =>
  `scripts/test-${name}.mjs`)], { showOutput: true });
const optionalReplays = checks.filter(([, , , interpreter]) => interpreter).length;
const totalChecks = checks.length + downloadableChecks.length;
console.log(`Offline acceptance passed (${withPytorch
  ? `${totalChecks} checks, including the CPU replays`
  : `${totalChecks - optionalReplays} recomputations, ${optionalReplays} optional PyTorch replays`}).`);
