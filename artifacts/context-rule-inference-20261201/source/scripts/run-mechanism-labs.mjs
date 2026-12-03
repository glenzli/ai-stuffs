import { spawn } from "node:child_process";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { archiveBundle, checkAsset, checkChecksumFile, filesIn, hash, writeCandidate } from "./experiment-bundles.mjs";

const settings = {
  "parameter-equivalence": {
    title: "神经元置换、未对齐合并与参数等价",
    page: "model-artifacts",
    upstream: "model-editing",
    upstreamFiles: ["model-editing-lab.py", "finetuning-attribution.py", "text_training_core.py",
      "learning_core.py", "framework-requirements.txt"],
  },
  grokking: { title: "模加法的延迟泛化与傅里叶干预", page: "grokking", extraFiles: [] },
  "reverse-facts": { title: "事实读取的正反方向、候选检索与双向监督", page: "reverse-facts", extraFiles: ["text_training_core.py"] },
  "finetuning-linearization": {
    title: "固定雅可比与非线性微调的对照",
    page: "finetuning-linearization",
    upstream: "finetuning-attribution",
    upstreamFiles: ["finetuning-attribution.py", "text_training_core.py", "learning_core.py", "framework-requirements.txt"],
    upstreamCheckpoints: ["base", "C1F1"],
  },
  "context-rule-inference": {
    title: "固定权重的规则选择、训练先验与当前证据",
    page: "learning-mechanisms",
    extraFiles: ["text_training_core.py"],
  },
  "rl-critical-decisions": {
    title: "可验证奖励、逐步策略替换与预算匹配的搜索",
    page: "rl-posttraining",
    extraFiles: [],
  },
  "reasoning-state-tracking": {
    title: "状态跟踪中的显式轨迹、占位符与隐藏循环",
    page: "reasoning-compute",
    extraFiles: [],
  },
};

const [onlyFlag, id, outFlag, bundleRoot, ...extra] = process.argv.slice(2);
if (onlyFlag !== "--only" || !Object.hasOwn(settings, id) || outFlag !== "--out-dir" ||
    !/^artifacts\/[\w-]+$/.test(bundleRoot || "") || extra.length) {
  throw new Error(`Usage: node scripts/run-mechanism-labs.mjs --only <${Object.keys(settings).join("|")}> --out-dir artifacts/<new-folder>`);
}

const config = settings[id];
const producer = `scripts/${id}-lab.py`;
const parents = await readFile("src/experiment-sources.json");
const parent = config.upstream ? JSON.parse(parents).experiments[config.upstream] : null;
if (config.upstream && !parent) throw new Error(`Missing accepted input study: ${config.upstream}`);
const sourceRoot = path.join(bundleRoot, "source");
const inputDir = path.join(sourceRoot, "inputs");
const evidenceDir = path.join(bundleRoot, id);
const python = process.env.FRAMEWORK_PYTHON || ".venv-framework/bin/python";
const startedAt = new Date().toISOString();

let parentSource, upstreamReportBytes;
if (parent) {
  upstreamReportBytes = await checkAsset(parent.report);
  await checkAsset(parent.source);
  const parentBundle = path.dirname(parent.source.path);
  await checkChecksumFile(parent.source.path, parentBundle);
  parentSource = path.join(parentBundle, "source");
}
await mkdir(bundleRoot);

const frozenHashes = {};
async function freeze(file, bytes) {
  bytes ??= await readFile(file);
  const target = path.join(sourceRoot, file);
  await mkdir(path.dirname(target), { recursive: true });
  await writeFile(target, bytes, { flag: "wx" });
  frozenHashes[file] = hash(bytes);
}

for (const file of [producer, "scripts/mechanism_lab.py", "scripts/run-mechanism-labs.mjs", "scripts/experiment-bundles.mjs"]) {
  await freeze(file);
}
if (parentSource) {
  for (const file of config.upstreamFiles) {
    const relative = `scripts/${file}`;
    await freeze(relative, await readFile(path.join(parentSource, relative)));
  }
  if (config.upstreamCheckpoints) {
    const upstreamReport = JSON.parse(upstreamReportBytes);
    const upstreamEvidence = path.dirname(parent.report.path);
    await freeze("inputs/report.json", upstreamReportBytes);
    await freeze("inputs/datasets.json", await checkAsset({
      ...upstreamReport.raw_files["datasets.json"], path: path.join(upstreamEvidence, "datasets.json"),
    }));
    for (const { seed, checkpoints } of upstreamReport.seeds) {
      if (!Number.isInteger(seed)) throw new Error("Invalid upstream checkpoint seed");
      for (const label of config.upstreamCheckpoints) {
        const relative = `checkpoints/seed-${seed}-${label}.pt`;
        const entry = checkpoints?.[label];
        if (entry?.path !== relative) throw new Error(`Missing upstream checkpoint: ${relative}`);
        await freeze(`inputs/${relative}`, await checkAsset({ ...entry, path: path.join(upstreamEvidence, relative) }));
      }
    }
  } else {
    for (const file of await filesIn(path.join(parentSource, "inputs"))) {
      await freeze(path.relative(parentSource, file), await readFile(file));
    }
  }
} else {
  for (const file of ["learning_core.py", "framework-requirements.txt", ...config.extraFiles]) {
    await freeze(`scripts/${file}`);
  }
}

function runPython(flag) {
  const args = ["-B", path.join(sourceRoot, producer), flag, evidenceDir];
  if (parentSource) args.push("--input-dir", inputDir);
  return new Promise((resolve, reject) => {
    const child = spawn(python, args, { stdio: "inherit" });
    child.once("error", reject);
    child.once("exit", (code, signal) => {
      if (code === 0) resolve();
      else reject(new Error(`Experiment ${id} failed (${signal || code}); partial output remains at ${bundleRoot}`));
    });
  });
}
await runPython("--out-dir");
await runPython("--verify");
for (const [file, digest] of Object.entries(frozenHashes)) {
  if (hash(await readFile(path.join(sourceRoot, file))) !== digest) throw new Error(`Frozen input or source changed: ${file}`);
}
const report = JSON.parse(await readFile(path.join(evidenceDir, "report.json"), "utf8"));
if (report.schema !== `${id}-v1` || report.status !== "passed" ||
    report.runtime?.device !== "cpu" || report.seeds?.length !== 3) {
  throw new Error(`Incomplete evidence for ${id}`);
}
const baseManifestSha256 = hash(parents);
await writeFile(path.join(evidenceDir, "run-environment.json"), JSON.stringify({
  started_at: startedAt,
  runtime: report.runtime,
  base_manifest_sha256: baseManifestSha256,
  ...(parent && { parent_report: parent.report }),
  frozen_sha256: frozenHashes,
}, null, 2) + "\n", { flag: "wx" });

const assets = await archiveBundle(bundleRoot, id);
await writeCandidate({
  root: bundleRoot, baseManifestSha256,
  entry: {
    id, title: config.title, pages: [config.page], schema: report.schema,
    status: report.status, runtime: report.runtime, created_at: startedAt,
    command: `node scripts/run-mechanism-labs.mjs --only ${id} --out-dir ${bundleRoot}`,
    ...assets,
  },
});
console.log(`${bundleRoot}/candidate.json（${(assets.archive.bytes / 1048576).toFixed(2)} MiB）`);
