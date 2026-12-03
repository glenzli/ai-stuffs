import { spawn } from "node:child_process";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { archiveBundle, hash, writeCandidate } from "./experiment-bundles.mjs";

const [flag, bundleRoot, ...extra] = process.argv.slice(2);
if (flag !== "--out-dir" || !/^artifacts\/[\w-]+$/.test(bundleRoot || "") || extra.length) {
  throw new Error("Usage: node scripts/run-finetuning-attribution.mjs --out-dir artifacts/<new-folder>");
}

const id = "finetuning-attribution";
const sourceRoot = path.join(bundleRoot, "source");
const evidenceDir = path.join(bundleRoot, id);
const producer = "scripts/finetuning-attribution.py";
const manifestBytes = await readFile("src/experiment-sources.json");
const requirements = "scripts/framework-requirements.txt";
const python = process.env.FRAMEWORK_PYTHON || ".venv-framework/bin/python";

await mkdir(bundleRoot);
const startedAt = new Date().toISOString();
const sourceHashes = {};
for (const file of [producer, "scripts/text_training_core.py", "scripts/learning_core.py",
  requirements, "scripts/run-finetuning-attribution.mjs", "scripts/experiment-bundles.mjs"]) {
  const source = await readFile(file);
  const frozen = path.join(sourceRoot, file);
  await mkdir(path.dirname(frozen), { recursive: true });
  await writeFile(frozen, source, { flag: "wx" });
  sourceHashes[file] = hash(source);
}

const runPython = (args) => new Promise((resolve, reject) => {
  const child = spawn(python, ["-B", path.join(sourceRoot, producer), ...args], { stdio: "inherit" });
  child.once("error", reject);
  child.once("exit", (code, signal) => {
    if (code === 0) resolve();
    else reject(new Error(`Fine-tuning lab failed (${signal || code}); partial output remains at ${bundleRoot}`));
  });
});
await runPython(["--out-dir", evidenceDir]);
await runPython(["--verify", evidenceDir]);
for (const [file, expected] of Object.entries(sourceHashes)) {
  if (hash(await readFile(path.join(sourceRoot, file))) !== expected) {
    throw new Error(`Executed source snapshot changed: ${file}`);
  }
}

const report = JSON.parse(await readFile(path.join(evidenceDir, "report.json"), "utf8"));
if (report.schema !== "finetuning-attribution-v1" || report.status !== "passed" ||
    report.runtime?.device !== "cpu" || !Array.isArray(report.seeds) || report.seeds.length < 2) {
  throw new Error("Incomplete reference fine-tuning report");
}
const baseManifestSha256 = hash(manifestBytes);
await writeFile(path.join(evidenceDir, "run-environment.json"), JSON.stringify({
  started_at: startedAt,
  runtime: report.runtime,
  source_sha256: sourceHashes,
  base_manifest_sha256: baseManifestSha256,
}, null, 2) + "\n", { flag: "wx" });

const assets = await archiveBundle(bundleRoot, id);
await writeCandidate({
  root: bundleRoot,
  baseManifestSha256,
  entry: {
    id, title: "小 decoder 的微调数据归因、反事实重训与激活替换",
    pages: [id], schema: report.schema, status: report.status, runtime: report.runtime,
    created_at: startedAt, command: `node scripts/run-finetuning-attribution.mjs --out-dir ${bundleRoot}`,
    ...assets,
  },
});
console.log(`可核验候选：${bundleRoot}/candidate.json，工件包 ${(assets.archive.bytes / 1048576).toFixed(2)} MiB。`);
