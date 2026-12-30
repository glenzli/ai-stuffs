import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import { parseFragment } from "parse5";

import { pages, site } from "../src/pages.mjs";
import { searchMetadata } from "../src/search.mjs";
import { createWikiSearch, sectionSearchEntries } from "../src/scripts/features/section-search.js";

const pageEntries = pages.map(({ file, title }) => ({
  ...searchMetadata[file],
  href: file,
  title: title.replace(" · " + site.name, ""),
}));
const search = createWikiSearch(pageEntries);

test("recent evidence queries lead directly to their sections", () => {
  const expected = new Map([
    ["check:offline", "reproducibility-lab.html#offline-checks"],
    ["上线回放", "inference-engine.html#serving-replay"],
    ["serving replay", "inference-engine.html#serving-replay"],
    ["评估预算", "paired-evaluation.html#pe-budget-allocation"],
    ["MoE 专家容量", "architecture-variants.html#moe-routing-capacity"],
    ["检查点 位置", "activation-checkpointing.html#checkpoint-placement"],
    ["前缀 尾段", "inference-engine.html#kv-prefix-tail"],
    ["语法 条件采样", "decoding-algorithms.html#grammar-conditioning"],
    ["蒸馏 尾部", "distillation-data.html#distillation-tail"],
    ["重复训练 边际", "scaling-laws.html#data-reuse-scaling"],
    ["CFG", "generation-mechanisms.html#diffusion-guidance"],
    ["KV 量化", "efficient-inference.html#kv-cache-quantization"],
    ["共形预测", "uncertainty-calibration.html#conformal-coverage"],
    ["Pass@k", "model-evaluation.html#pass-at-k-protocol"],
    ["loss 配比", "training-failures.html#loss-mixture-shift"],
    ["分块 prefill", "inference-engine.html#prefill-stalls"],
    ["发布验收", "model-evaluation.html#release-decision"],
    ["发布门槛", "model-evaluation.html#release-decision"],
    ["Flow Matching", "generation-mechanisms.html#flow-matching"],
    ["流匹配", "generation-mechanisms.html#flow-matching"],
    ["RAG 证据链", "retrieval-project.html#rag-evidence-chain"],
    ["RAG证据链", "retrieval-project.html#rag-evidence-chain"],
    ["TRIP", "scaling-laws.html#thoughtful-pretraining"],
    ["FLUNG", "generation-mechanisms.html#flung-text-flow"],
    ["Olmo 因果路由", "architecture-variants.html#olmo-causal-routing"],
    ["LoD Attention", "attention-kernels.html#lod-attention"],
    ["Reader Outcome Rewards", "model-evaluation.html#reader-outcome-rewards"],
    ["MFlashKV", "inference-engine.html#mflashkv-lookahead"],
    ["Native Sparse DeltaNet", "architecture-variants.html#native-sparse-deltanet"],
    ["Reversal Blocking", "reasoning-compute.html#reversal-blocking"],
    ["Qwen4 PLE", "model-case-studies.html#qwen4-ngram-embedding"],
    ["Molmo 3", "multimodal.html#molmo3-grounding-heads"],
    ["text to tokens", "inference-engine.html#first-text-tokens"],
    ["byte-level BPE", "data-tokenizer.html#text-byte-merges"],
    ["PanPipe", "training-systems-deep.html#panpipe-slot"],
    ["Asynchronous RL Done Right", "rl-posttraining.html#async-rl-queues"],
    ["Context Bookmarking", "agents-context.html#context-bookmarking"],
    ["Basil 1B", "generation-mechanisms.html#basil-two-loops"],
  ]);
  for (const [query, href] of expected) {
    assert.equal(search(query)[0]?.href, href, query);
  }
});

test("search normalizes spacing, case, width and alternative hyphens", () => {
  for (const [alias, href] of [
    ["  MOE　 专家容量 ", "architecture-variants.html#moe-routing-capacity"],
    ["Ｐａｓｓ＠Ｋ", "model-evaluation.html#pass-at-k-protocol"],
    ["Top‑k   蒸馏", "distillation-data.html#distillation-tail"],
    ["Classifier–Free Guidance", "generation-mechanisms.html#diffusion-guidance"],
    ["KV缓存量化", "efficient-inference.html#kv-cache-quantization"],
    ["Chunked　Prefill", "inference-engine.html#prefill-stalls"],
  ]) {
    assert.equal(search(alias)[0]?.href, href, alias);
  }
});

test("blank and existing page queries preserve the page listing and order", () => {
  const ordered = [...pageEntries].sort((a, b) => b.priority - a.priority);
  assert.deepEqual(search(""), ordered);
  assert.deepEqual(search(" 　\t "), ordered);
  for (const query of ["J-space", "判分器", "梯度 累积", "Pass@k"]) {
    const terms = query.toLowerCase().split(" ");
    const expected = ordered.filter(({ title, summary, terms: keywords }) =>
      terms.every(term => [title, summary, keywords].join(" ").toLowerCase().includes(term))
    );
    assert.ok(expected.length, query);
    assert.deepEqual(search(query).filter(({ href }) => !href.includes("#")), expected, query);
  }
  assert.deepEqual(search("不存在的检索词 999999"), []);
});

function headingsIn(node, headings = new Map()) {
  if (node.tagName === "h2" || node.tagName === "h3") {
    const id = node.attrs.find(attr => attr.name === "id")?.value;
    if (id) {
      const nodes = headings.get(id) ?? [];
      nodes.push(node);
      headings.set(id, nodes);
    }
  }
  for (const child of node.childNodes ?? []) headingsIn(child, headings);
  return headings;
}

function headingText(node) {
  if (node.nodeName === "#text") return node.value;
  return (node.childNodes ?? []).map(headingText).join("");
}

test("every section result names a unique authored heading", async () => {
  const hrefs = new Set(sectionSearchEntries.map(({ href }) => href));
  assert.equal(hrefs.size, sectionSearchEntries.length);
  const pageHrefs = new Set(pageEntries.map(({ href }) => href));
  const byPage = new Map();
  for (const { href, title } of sectionSearchEntries) {
    const [page, anchor] = href.split("#");
    assert.ok(pageHrefs.has(page) && anchor, href);
    if (!byPage.has(page)) {
      const source = await readFile(new URL("../src/content/" + page, import.meta.url), "utf8");
      byPage.set(page, headingsIn(parseFragment(source)));
    }
    const headings = byPage.get(page).get(anchor) ?? [];
    assert.equal(headings.length, 1, href);
    assert.equal(headingText(headings[0]).replace(/\s+/g, " ").trim(), title, href);
  }
});
