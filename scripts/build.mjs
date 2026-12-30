import { copyFile, cp, mkdir, readFile, rm, readdir, writeFile } from "node:fs/promises";
import { createHash } from "node:crypto";
import path from "node:path";
import { pages, site } from "../src/pages.mjs";
import { searchMetadata } from "../src/search.mjs";
import { pageEvidence, sources } from "../src/references.mjs";
import { wikiGroups, pageLabel, icon } from "../src/wiki.mjs";
import { renderMath } from "./render-math.mjs";
import katex from "katex";
import { renderLearningPath, renderChapterReferences, renderLearningBranches, renderReadingContext, renderLearningContinuation } from "./render-learning.mjs";
import { renderReversalWalkthrough } from "./render-reversal-walkthrough.mjs";
import { renderProcessDemos } from "./render-process-demos.mjs";
import { renderProcessSketches } from "./render-process-sketches.mjs";
import { verifyExperimentSources, copyExperimentSources, renderExperimentSources, learningRunSummaries } from "./experiment-sources.mjs";
import { renderExperimentNavigator } from "./render-experiment-navigator.mjs";
import { renderFinetuningAttribution } from "./render-finetuning-attribution.mjs";
import { renderModelEditing } from "./render-model-editing.mjs";
import { renderGrokking, renderParameterEquivalence, renderReverseFacts } from "./render-mechanism-labs.mjs";
import { renderFinetuningLinearization } from "./render-finetuning-linearization.mjs";
import { renderContextRuleInference } from "./render-context-rule-inference.mjs";
import { renderRlCriticalDecisions } from "./render-rl-critical-decisions.mjs";
import { renderReasoningStateTracking } from "./render-reasoning-state-tracking.mjs";
import { addReadingLanguageLinks, englishDocument } from "./render-english.mjs";

const root = process.cwd();
const outDir = path.join(root, "dist");
const globalStyles = ["tokens", "layout", "shared", "reading"];
const featureExports = {
  "sampling-state": "initSamplingState",
  "experiment-navigator": "initExperimentNavigator",
  "padding-inference": "initPaddingInference",
  "retrieval-filtering": "initRetrievalFiltering",
  "accumulation": "initAccumulation",
  "retrieval-comparison": "initRetrievalComparison",
  "text-evaluation-audit": "initTextEvaluationAudit",
  "language-baselines": "initLanguageBaselines",
  "matched-budget": "initMatchedBudget",
  "retrieval-project": "initRetrievalProject",
  "experiment-check": "initExperimentCheck",
  "practice-reports": "initPracticeReports",
  "home": "initHome",
  "process-demos": "initProcessDemos",
  "representation": "initRepresentation",
  "representation-deep": "initRepresentationDeep",
  "training": "initTraining",
  "training-deep": "initTrainingDeep",
  "posttraining": "initPosttraining",
  "posttraining-deep": "initPosttrainingDeep",
  "retrieval-lab": "initRetrievalLab",
  "engineering": "initEngineering",
  "simulator": "initSimulator",
  "transformer-evolution": "initTransformerEvolution",
  "transformer-anatomy": "initTransformerAnatomy",
  "inference-engine": "initInferenceEngine",
  "data-tokenizer": "initDataTokenizer",
  "data-curation": "initDataCuration",
  "evaluation": "initEvaluation",
  "model-artifacts": "initModelArtifacts",
  "training-systems": "initTrainingSystems",
  "architecture-variants": "initArchitectureVariants",
  "scaling-laws": "initScalingLaws",
  "rl-posttraining": "initRlPosttraining",
  "model-cases": "initModelCases",
  "engineer-guide": "initEngineerGuide",
  "site-index": "initSiteIndex",
  "wiki-shell": "initWikiShell",
  "reasoning-compute": "initReasoningCompute",
  "generation-mechanisms": "initGenerationMechanisms",
  "multimodal": "initMultimodal",
  "agents-context": "initAgentsContext",
  "distillation-data": "initDistillationData",
  "efficient-inference": "initEfficientInference",
  "optimization-dynamics": "initOptimizationDynamics",
  "parallel-correctness": "initParallelCorrectness",
  "performance-analysis": "initPerformanceAnalysis",
  "engineering-cases": "initEngineeringCases",
  "finetuning-recipe": "initFinetuningRecipe",
  "rl-dynamics": "initRlDynamics",
  "on-policy-distillation": "initOnPolicyDistillation",
  "agent-memory": "initAgentMemory",
  "evaluation-reliability": "initEvaluationReliability",
  "multimodal-stream": "initMultimodalStream",
  "uncertainty-calibration": "initUncertaintyCalibration",
  "continual-learning": "initContinualLearning",
  "learning-mechanisms": "initLearningMechanisms",
  "training-environments": "initTrainingEnvironments",
  "reasoning-evidence": "initReasoningEvidence",
  "matrix-optimizer": "initMatrixOptimizer",
  "backpropagation": "initBackpropagation",
  "numerical-computing": "initNumericalComputing",
  "attention-kernels": "initAttentionKernels",
  "distributed-execution": "initDistributedExecution",
  "activation-checkpointing": "initActivationCheckpointing",
  "decoding-algorithms": "initDecodingAlgorithms",
  "data-order": "initDataOrder",
  "bpe-mechanics": "initBpeMechanics",
  "tensor-layout": "initTensorLayout",
  "vocab-parallel": "initVocabParallel",
  "pipeline-schedule": "initPipelineSchedule",
  "serving-scheduler": "initServingScheduler",
  "engineering-check": "initEngineeringCheck",
  "position-cache": "initPositionCache",
  "mixed-precision-step": "initMixedPrecisionStep",
  "checkpoint-replay": "initCheckpointReplay",
  "fsdp-lifecycle": "initFsdpLifecycle",
  "moe-dispatch": "initMoeDispatch",
  "speculative-probability": "initSpeculativeProbability",
  "packing-correctness": "initPackingCorrectness",
  "lora-mechanics": "initLoraMechanics",
  "contrastive-distributed": "initContrastiveDistributed",
  "attention-backward": "initAttentionBackward",
  "gradient-cache": "initGradientCache",
  "sharded-clipping": "initShardedClipping",
  "memory-report": "initMemoryReport",
  "context-parallel": "initContextParallel",
  "rl-update": "initRlUpdate",
  "quantized-linear": "initQuantizedLinear",
  "paired-evaluation": "initPairedEvaluation",
  "ann-index": "initAnnIndex",
  "learning-run": "initLearningRun",
  "training-failures": "initTrainingFailures",
  "initialization-width": "initInitializationWidth",
  "batch-noise": "initBatchNoise",
  "chunked-cross-entropy": "initChunkedCrossEntropy",
};

const escapeHtml = (value) => String(value)
  .replaceAll("&", "&amp;")
  .replaceAll("<", "&lt;")
  .replaceAll(">", "&gt;")
  .replaceAll('"', "&quot;");

const read = (file) => readFile(path.join(root, file), "utf8");
const hash = (content) => createHash("sha256").update(content).digest("hex").slice(0, 10);
const baseUrl = process.env.SITE_URL || site.url;
const [englishCopy, englishMessages, runtimeCases] = await Promise.all([
  read("src/locales/en/readings.json").then(JSON.parse),
  read("src/locales/en/interface.json").then(JSON.parse),
  read("docs/evidence/2026-12-runtime-cases/inputs.json").then(JSON.parse),
]);
const examples = {
  reversal: renderReversalWalkthrough(runtimeCases.shift),
  process: renderProcessDemos(runtimeCases),
  sketch: renderProcessSketches(runtimeCases),
};
const localizedPages = [];
const englishPages = [];

const layout = await read("src/layouts/base.html");
const coreSource = await read("src/scripts/core.js");
const featureFiles = await readdir(path.join(root, "src/scripts/features"));
const cssCache = new Map();

for (const style of [...new Set(pages.flatMap((page) => page.styles).concat(globalStyles, "overrides", "wiki", "math"))]) {
  cssCache.set(style, await read(`src/styles/${style}.css`));
}

const slugs = new Set();
const renderedContent = new Map();
for (const page of pages) {
  if (slugs.has(page.slug)) throw new Error(`Duplicate page slug: ${page.slug}`);
  slugs.add(page.slug);
  renderedContent.set(page.slug, renderMath(await read(`src/content/${page.slug}.html`), `${page.slug}.html`));
  for (const style of page.styles) {
    if (!cssCache.has(style)) throw new Error(`Missing stylesheet for ${page.slug}: ${style}`);
  }
  for (const feature of page.features) {
    if (!featureExports[feature]) throw new Error(`Missing feature export for ${page.slug}: ${feature}`);
    if (!featureFiles.includes(`${feature}.js`)) throw new Error(`Missing feature module for ${page.slug}: ${feature}`);
  }
}

// Validate authored formulas before replacing the currently served output.
const experimentSources = await verifyExperimentSources();
const learningSummaries = learningRunSummaries(experimentSources);
const experimentNavigator = renderExperimentNavigator(experimentSources);
const finetuningAttribution = renderFinetuningAttribution(
  experimentSources.find(item => item.id === "finetuning-attribution")?.reportData,
);
const modelEditing = await renderModelEditing(experimentSources.find(item => item.id === "model-editing"));
const parameterEquivalence = renderParameterEquivalence(experimentSources.find(item => item.id === "parameter-equivalence")?.reportData);
const grokking = renderGrokking(experimentSources.find(item => item.id === "grokking")?.reportData);
const reverseFacts = renderReverseFacts(experimentSources.find(item => item.id === "reverse-facts")?.reportData);
const reportFor = id => experimentSources.find(item => item.id === id)?.reportData;
const finetuningLinearization = renderFinetuningLinearization(reportFor("finetuning-linearization"));
const contextRuleInference = renderContextRuleInference(reportFor("context-rule-inference"));
const rlCriticalDecisions = renderRlCriticalDecisions(reportFor("rl-critical-decisions"));
const reasoningStateTracking = renderReasoningStateTracking(reportFor("reasoning-state-tracking"));
await rm(outDir, { recursive: true, force: true });
await mkdir(path.join(outDir, "assets/js/features"), { recursive: true });
await mkdir(path.join(outDir, "assets/js/data"), { recursive: true });
await mkdir(path.join(outDir, "assets"), { recursive: true });
await copyExperimentSources(experimentSources, outDir);

for (const [name, dataFile] of [
  ["loop-depth", "inputs.json"],
  ["2026-12-methods", "inputs.json"],
  ["2026-12-structures", "inputs.json"],
  ["2026-12-runtime-cases", "inputs.json"],
  ["serving-replay", "report.json"],
]) {
  const evidenceAssets = path.join(outDir, "assets/evidence", name);
  await mkdir(evidenceAssets, { recursive: true });
  await Promise.all(["check.py", dataFile].map(file =>
    copyFile(path.join(root, "docs/evidence", name, file), path.join(evidenceAssets, file))
  ));
}
await copyFile(path.join(root, "src/assets/favicon.svg"), path.join(outDir, "assets/favicon.svg"));
await copyFile(path.join(root, "src/assets/lucide-LICENSE.txt"), path.join(outDir, "assets/lucide-LICENSE.txt"));
const katexDir = `assets/katex-${katex.version}`;
await mkdir(path.join(outDir, katexDir), { recursive: true });
await copyFile(path.join(root, "node_modules/katex/dist/katex.min.css"), path.join(outDir, katexDir, "katex.min.css"));
await cp(path.join(root, "node_modules/katex/dist/fonts"), path.join(outDir, katexDir, "fonts"), { recursive: true });
await copyFile(path.join(root, "node_modules/katex/LICENSE"), path.join(outDir, katexDir, "LICENSE"));
const coreName = `core.${hash(coreSource)}.js`;
await writeFile(path.join(outDir, "assets/js", coreName), coreSource);
const searchIndex = pages.map((page) => {
  const metadata = searchMetadata[page.file];
  if (!metadata) throw new Error(`Missing search metadata for ${page.file}`);
  return {
    href: page.file,
    title: page.title.replace(` · ${site.name}`, ""),
    summary: metadata.summary,
    terms: metadata.terms,
    priority: metadata.priority,
  };
});
const searchSource = `export const searchIndex = ${JSON.stringify(searchIndex, null, 2)};\n`;
const searchName = `search-index.${hash(searchSource)}.js`;
await writeFile(path.join(outDir, "assets/js/data", searchName), searchSource);
const featureNames = new Map();
const featureDependencies = new Map();
const pendingFeatures = new Set();
const reportSharedNames = new Map();
for (const slug of ["experiment-ui", "experiment-view"]) {
  const source = await read(`src/scripts/${slug}.js`), name = `${slug}.${hash(source)}.js`;
  reportSharedNames.set(slug, name);
  await writeFile(path.join(outDir, "assets/js", name), source);
}
async function writeFeature(slug) {
  if (featureNames.has(slug)) return featureNames.get(slug);
  if (pendingFeatures.has(slug)) throw new Error(`Circular feature dependency: ${slug}`);
  pendingFeatures.add(slug);
  let versioned = (await read(`src/scripts/features/${slug}.js`))
    .replaceAll('from "../core.js"', `from "../${coreName}"`)
    .replaceAll('"../data/search-index.js"', `"../data/${searchName}"`);
  for (const [shared, name] of reportSharedNames) {
    for (const quote of ['"', "'"]) versioned = versioned.replaceAll(`from ${quote}../${shared}.js${quote}`, `from "../${name}"`);
  }
  const imports = [...versioned.matchAll(/\b(?:from\s+|import\(\s*)(["'])\.\/([\w-]+)\.js\1/g)];
  featureDependencies.set(slug, imports.map(match => match[2]));
  for (const match of imports) {
    const dependency = await writeFeature(match[2]);
    versioned = versioned.replaceAll(`${match[1]}./${match[2]}.js${match[1]}`, `"./${dependency}"`);
  }
  const name = `${slug}.${hash(versioned)}.js`;
  featureNames.set(slug, name);
  pendingFeatures.delete(slug);
  await writeFile(path.join(outDir, "assets/js/features", name), versioned);
  return name;
}
for (const file of featureFiles) await writeFeature(file.replace(/\.js$/, ""));

let equationCount = 0;
for (const page of pages) {
  const math = renderedContent.get(page.slug);
  const content = math.html
    .replaceAll(/\{\{(reversal|process|sketch):(\w+)\}\}/g, (_, group, name) => {
      if (!Object.hasOwn(examples[group], name)) throw new Error(`Unknown ${group} example ${name} in ${page.file}`);
      return examples[group][name].trim();
    })
    .replaceAll("{{readingContents}}", renderLearningPath())
    .replaceAll("{{chapterReferences}}", renderChapterReferences())
    .replaceAll("{{learningBranches}}", renderLearningBranches())
    .replaceAll("{{experimentNavigator}}", experimentNavigator)
    .replaceAll("{{experimentSources}}", renderExperimentSources(page.slug, experimentSources))
    .replaceAll("{{finetuningAttributionResults}}", () => finetuningAttribution)
    .replaceAll("{{modelEditingResults}}", () => modelEditing)
    .replaceAll("{{parameterEquivalenceResults}}", () => parameterEquivalence)
    .replaceAll("{{grokkingTrajectory}}", () => grokking.trajectory)
    .replaceAll("{{grokkingInterventions}}", () => grokking.intervention)
    .replaceAll("{{reverseFactsResults}}", () => reverseFacts)
    .replaceAll("{{finetuningLinearizationResults}}", () => finetuningLinearization)
    .replaceAll("{{contextRuleInferenceResults}}", () => contextRuleInference)
    .replaceAll("{{rlCriticalDecisionsResults}}", () => rlCriticalDecisions)
    .replaceAll("{{reasoningStateTrackingResults}}", () => reasoningStateTracking)
    .replaceAll("{{learningRunSummary}}", escapeHtml(learningSummaries.intro))
    .replaceAll("{{learningRunLimitSummary}}", escapeHtml(learningSummaries.limits))
    .replaceAll("{{learningReportPath}}", escapeHtml(learningSummaries.reportPath));
  equationCount += math.count;
  const evidence = pageEvidence[page.slug];
  if (!evidence) throw new Error(`Missing evidence metadata: ${page.slug}`);
  const sourceLinks = evidence.refs.map((key) => {
    const source = sources[key];
    if (!source) throw new Error(`Unknown source: ${key}`);
    return `<li><a href="${escapeHtml(source.url)}" target="_blank" rel="noopener noreferrer">${escapeHtml(source.title)}</a><span>${escapeHtml(source.note)}</span></li>`;
  }).join("\n");
  const evidenceHtml = `<section class="page-evidence" aria-labelledby="page-evidence-title" id="page-evidence">
    <h2 id="page-evidence-title">适用范围与一手资料</h2>
    <p>${escapeHtml(evidence.scope)}</p>
    <details><summary>公式与机制的原始依据 · ${evidence.refs.length} 项</summary><ul>${sourceLinks}</ul></details>
  </section>`;
  const library = wikiGroups.map((group) => `<div class="wiki-nav-group"><h2>${escapeHtml(group.title)}</h2>${group.pages.map(([slug, label]) => {
    const target = pages.find(item => item.slug === slug);
    if (!target) throw new Error(`Missing library page: ${slug}`);
    return `<a href="${target.file}"${slug === page.slug ? ' aria-current="page"' : ""}>${escapeHtml(label)}</a>`;
  }).join("\n")}</div>`).join("\n");
  const footer = page.footer.map((item) => `<p>${item}</p>`).join("\n");
  const styles = [...globalStyles, ...page.styles, "overrides", "wiki", "math"];
  const css = styles.map((name) => `/* ${name}.css */\n${cssCache.get(name)}`).join("\n");
  const cssName = `${page.slug}.${hash(css)}.css`;
  await writeFile(path.join(outDir, "assets", cssName), css);

  const imports = [`import { initCore } from "./js/${coreName}";`];
  const calls = ["initCore();"];
  ["wiki-shell", ...page.features].forEach((feature, index) => {
    const exportName = featureExports[feature];
    if (!exportName) throw new Error(`Unknown feature: ${feature}`);
    const featureName = featureNames.get(feature);
    if (!featureName) throw new Error(`Missing feature module: ${feature}`);
    imports.push(`import { ${exportName} as initFeature${index} } from "./js/features/${featureName}";`);
    calls.push(`initFeature${index}();`);
  });
  const entry = `${imports.join("\n")}\n\n${calls.join("\n")}\ndocument.documentElement.dataset.wikiReady = "true";\n`;
  const jsName = `${page.slug}.${hash(entry)}.js`;
  await writeFile(path.join(outDir, "assets", jsName), entry);

  const html = layout
    .replaceAll("{{title}}", escapeHtml(page.title))
    .replaceAll("{{description}}", escapeHtml(page.description))
    .replaceAll("{{bodyPage}}", escapeHtml(page.bodyPage))
    .replaceAll("{{library}}", library)
    .replaceAll("{{pageLabel}}", escapeHtml(pageLabel(page.slug)))
    .replaceAll("{{iconPanel}}", icon("panel"))
    .replaceAll("{{iconSearch}}", icon("search"))
    .replaceAll("{{iconTheme}}", icon("theme"))
    .replaceAll("{{iconClose}}", icon("close"))
    .replaceAll("{{iconUp}}", icon("up"))
    .replaceAll("{{footer}}", footer)
    .replaceAll("{{content}}", content)
    .replaceAll("{{readingContext}}", renderReadingContext(page.slug))
    .replaceAll("{{learningContinuation}}", renderLearningContinuation(page.slug))
    .replaceAll("{{mathStyles}}", math.count ? `<link rel="stylesheet" href="${katexDir}/katex.min.css">` : "")
    .replaceAll("{{evidence}}", evidenceHtml)
    .replaceAll("{{cssPath}}", `assets/${cssName}`)
    .replaceAll("{{jsPath}}", `assets/${jsName}`);
  const chinese = addReadingLanguageLinks(html, page.file, "zh", baseUrl);
  await writeFile(path.join(outDir, page.file), chinese);
  localizedPages.push({ file: page.file, locale: "zh", title: page.title, description: page.description });
  englishPages.push({ page, jsName, entry, ...englishDocument(html, englishCopy, page.file) });
}

const runtime = await read("src/scripts/english-runtime.js");
const runtimeName = `english-runtime.${hash(runtime)}.js`;
await writeFile(path.join(outDir, "assets/js", runtimeName), runtime);

const englishIndex = englishPages.map(({ page, title, description }, index) => ({
  href: page.file,
  title: title.replace(/ · Model Engineering Wiki$/, ""),
  summary: description,
  terms: searchIndex[index].terms,
  priority: searchIndex[index].priority,
}));
const enIndexSource = `export const searchIndex = ${JSON.stringify(englishIndex)};\n`;
const enIndexName = `search-index-en.${hash(enIndexSource)}.js`;
await writeFile(path.join(outDir, "assets/js/data", enIndexName), enIndexSource);

const englishSearchModules = new Map();
for (const feature of ["wiki-shell", "site-index"]) {
  const name = featureNames.get(feature);
  const source = await readFile(path.join(outDir, "assets/js/features", name), "utf8");
  const english = source.replace(`../data/${searchName}`, `../data/${enIndexName}`);
  const englishName = `${feature}-en.${hash(english)}.js`;
  await writeFile(path.join(outDir, "assets/js/features", englishName), english);
  englishSearchModules.set(name, englishName);
}
await mkdir(path.join(outDir, "en"), { recursive: true });

const uiFiles = new Set();
for (const { page, jsName, entry, markup, title, description } of englishPages) {
  const featureSlugs = new Set(["wiki-shell", ...page.features]);
  for (const slug of featureSlugs) {
    featureDependencies.get(slug).forEach(dependency => featureSlugs.add(dependency));
  }
  const copy = Object.assign({}, englishMessages.common, ...[...featureSlugs].sort().map(slug => englishMessages.features[slug]));
  const uiSource = `export const copy = ${JSON.stringify(copy)};\n`;
  const uiName = `english-ui.${hash(uiSource)}.js`;
  if (!uiFiles.has(uiName)) {
    await writeFile(path.join(outDir, "assets/js/data", uiName), uiSource);
    uiFiles.add(uiName);
  }
  let localizedEntry = entry;
  for (const [name, englishName] of englishSearchModules) {
    localizedEntry = localizedEntry.replace(`./js/features/${name}`, `./js/features/${englishName}`);
  }
  const enEntry = `import { installEnglishCopy } from "./js/${runtimeName}";\nimport { copy } from "./js/data/${uiName}";\n` +
    localizedEntry
      .replace("initCore();", "installEnglishCopy(copy);\ninitCore();")
      .replace("initFeature0();", "initFeature0(copy);");
  const enJsName = `${page.slug}-en.${hash(enEntry)}.js`;
  await writeFile(path.join(outDir, "assets", enJsName), enEntry);
  const english = addReadingLanguageLinks(markup.replace(`../assets/${jsName}`, `../assets/${enJsName}`), page.file, "en", baseUrl);
  const file = `en/${page.file}`;
  await writeFile(path.join(outDir, file), english);
  localizedPages.push({ file, locale: "en", title, description });
}

await writeFile(path.join(outDir, "reading-locales.json"), `${JSON.stringify(localizedPages, null, 2)}\n`);
const sitemap = `<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
${localizedPages.map((page) => `  <url><loc>${new URL(page.file, baseUrl).href}</loc></url>`).join("\n")}
</urlset>
`;
await writeFile(path.join(outDir, "sitemap.xml"), sitemap);
await writeFile(path.join(outDir, "robots.txt"), `User-agent: *\nAllow: /\nSitemap: ${new URL("sitemap.xml", baseUrl).href}\n`);

console.log(`Built ${localizedPages.length} pages from ${pages.length} topics with ${equationCount} authored equations into dist/.`);
