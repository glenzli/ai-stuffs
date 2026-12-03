import { spawn } from "node:child_process";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { archiveBundle, checkAsset, checkChecksumFile, hash, writeCandidate } from "./experiment-bundles.mjs";

const [flag, bundleRoot, ...extra] = process.argv.slice(2);
if (flag !== "--out-dir" || !/^artifacts\/[\w-]+$/.test(bundleRoot || "") || extra.length) {
  throw new Error("Usage: node scripts/run-model-editing-lab.mjs --out-dir artifacts/<new-folder>");
}

const id = "model-editing";
const producer = "scripts/model-editing-lab.py";
const sourceRoot = path.join(bundleRoot, "source");
const inputDir = path.join(sourceRoot, "inputs");
const evidenceDir = path.join(bundleRoot, id);
const python = process.env.FRAMEWORK_PYTHON || ".venv-framework/bin/python";
const manifestBytes = await readFile("src/experiment-sources.json");
const upstream = JSON.parse(manifestBytes).experiments["finetuning-attribution"];
const upstreamReportBytes = await checkAsset(upstream.report);
const upstreamReport = JSON.parse(upstreamReportBytes);
if (upstreamReport.schema !== "finetuning-attribution-v1" || upstreamReport.status !== "passed" ||
    upstreamReport.run_mode !== "full") {
  throw new Error("The editing lab needs a complete accepted fine-tuning report");
}
const upstreamEvidence = path.dirname(upstream.report.path);
const upstreamBundle = path.dirname(upstream.source.path);
await checkAsset(upstream.source);
await checkChecksumFile(upstream.source.path, upstreamBundle);

await mkdir(bundleRoot);
const startedAt = new Date().toISOString();
const frozenHashes = {};
async function freeze(file, bytes) {
  const target = path.join(sourceRoot, file);
  await mkdir(path.dirname(target), { recursive: true });
  await writeFile(target, bytes, { flag: "wx" });
  frozenHashes[file] = hash(bytes);
}

for (const file of [producer, "scripts/run-model-editing-lab.mjs", "scripts/experiment-bundles.mjs"]) {
  await freeze(file, await readFile(file));
}
for (const file of ["scripts/finetuning-attribution.py", "scripts/text_training_core.py",
  "scripts/learning_core.py", "scripts/framework-requirements.txt"]) {
  const bytes = await readFile(path.join(upstreamBundle, "source", file));
  if (hash(bytes) !== upstreamReport.sources_sha256[file]) {
    throw new Error(`Upstream executed source changed: ${file}`);
  }
  await freeze(file, bytes);
}

await freeze("inputs/report.json", upstreamReportBytes);
const datasets = await checkAsset({
  ...upstreamReport.raw_files["datasets.json"],
  path: path.join(upstreamEvidence, "datasets.json"),
});
await freeze("inputs/datasets.json", datasets);
for (const { seed, checkpoints } of upstreamReport.seeds) {
  const file = `checkpoints/seed-${seed}-C0F1.pt`;
  const snapshot = checkpoints.C0F1;
  if (!Number.isInteger(seed) || snapshot?.path !== file) {
    throw new Error("Unexpected upstream checkpoint identity");
  }
  await freeze(`inputs/${file}`, await checkAsset({ ...snapshot, path: path.join(upstreamEvidence, file) }));
}

const runPython = (flag) => new Promise((resolve, reject) => {
  const args = ["-B", path.join(sourceRoot, producer), "--input-dir", inputDir, flag, evidenceDir];
  const child = spawn(python, args, { stdio: "inherit" });
  child.once("error", reject);
  child.once("exit", (code, signal) => {
    if (code === 0) resolve();
    else reject(new Error(`Weight-editing lab failed (${signal || code}); partial output remains at ${bundleRoot}`));
  });
});
await runPython("--out-dir");
await runPython("--verify");
for (const [file, expected] of Object.entries(frozenHashes)) {
  if (hash(await readFile(path.join(sourceRoot, file))) !== expected) {
    throw new Error(`Frozen input or source changed: ${file}`);
  }
}

const report = JSON.parse(await readFile(path.join(evidenceDir, "report.json"), "utf8"));
if (report.schema !== "model-editing-v1" || report.status !== "passed" ||
    report.runtime?.device !== "cpu" || report.seeds?.length !== upstreamReport.seeds.length) {
  throw new Error("Incomplete weight-editing evidence");
}
const baseManifestSha256 = hash(manifestBytes);
await writeFile(path.join(evidenceDir, "run-environment.json"), JSON.stringify({
  started_at: startedAt,
  runtime: report.runtime,
  base_manifest_sha256: baseManifestSha256,
  parent_report: upstream.report,
  frozen_sha256: frozenHashes,
}, null, 2) + "\n", { flag: "wx" });

const assets = await archiveBundle(bundleRoot, id);
await writeCandidate({
  root: bundleRoot,
  baseManifestSha256,
  entry: {
    id, title: "小 decoder 的秩一权重编辑、保留约束与自由生成",
    pages: [id], schema: report.schema, status: report.status, runtime: report.runtime,
    created_at: startedAt, command: `node scripts/run-model-editing-lab.mjs --out-dir ${bundleRoot}`,
    ...assets,
  },
});
console.log(`可核验候选：${bundleRoot}/candidate.json，工件包 ${(assets.archive.bytes / 1048576).toFixed(2)} MiB。`);
