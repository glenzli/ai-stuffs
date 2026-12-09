import assert from "node:assert/strict";
import test from "node:test";
import { englishDocument, addReadingLanguageLinks } from "./render-english.mjs";
import { localizeRenderedText } from "../src/scripts/english-runtime.js";
import { createWikiSearch, sectionSearchEntries } from "../src/scripts/features/section-search.js";

const chinese = '<!doctype html><html lang="zh-CN"><head><title>微调</title><meta name="description" content="冻结权重"></head><body><!-- wiki-language-switch --><p id="scope">用 <code>x</code> 核对 <a href="training.html#loss">这一步</a>。</p><a href="assets/experiments/report.json" download>报告</a></body></html>';
const copy = {
  微调: "Fine-tuning",
  冻结权重: "Freeze the weights",
  这一步: "this step",
  "用 [[0]] 核对 [[1]]。": "Check [[1]] with [[0]].",
  报告: "Report",
};

test("English reading copy preserves anchors, references, and the inline technical elements", () => {
  const localized = englishDocument(chinese, copy, "finetuning.html");
  assert.equal(localized.title, "Fine-tuning");
  assert.equal(localized.description, "Freeze the weights");
  assert.match(localized.markup, /<html lang="en">/);
  assert.match(localized.markup, /<p id="scope">Check <a href="training.html#loss">this step<\/a> with <code>x<\/code>\.<\/p>/);
  assert.match(localized.markup, /href="\.\.\/assets\/experiments\/report\.json" download=""/);
});

test("each language choice links to the same topic and only one is current", () => {
  const base = "https://example.org/wiki/";
  const zh = addReadingLanguageLinks(chinese, "finetuning.html", "zh", base);
  const en = addReadingLanguageLinks(englishDocument(chinese, copy, "finetuning.html").markup, "finetuning.html", "en", base);
  assert.match(zh, /href="en\/finetuning\.html" lang="en"/);
  assert.match(en, /href="\.\.\/finetuning\.html" lang="zh-CN"/);
  assert.match(zh, /data-wiki-language="zh" aria-current="page"/);
  assert.match(en, /data-wiki-language="en" aria-current="page"/);
  assert.match(en, /hreflang="en" href="https:\/\/example\.org\/wiki\/en\/finetuning\.html"/);
});

test("a mismatched English entry identifies the page that needs review", () => {
  assert.throws(() => englishDocument(chinese, {}, "finetuning.html"), /finetuning\.html: .*missing English units/);
  assert.throws(() => englishDocument(chinese, { ...copy, "用 [[0]] 核对 [[1]]。": "Check [[1]]." }, "finetuning.html"), /inline markup placeholders/);
});

test("interaction copy retains values and untouched experiment inputs", () => {
  const messages = { "恢复到第 [[0]] 步": "Resumed at step [[0]]", "复算": "Recompute" };
  assert.equal(localizeRenderedText("恢复到第 150 步", messages), "Resumed at step 150");
  assert.equal(localizeRenderedText(" 复算 ", messages), " Recompute ");
  assert.equal(localizeRenderedText("模型看到的原始语料", messages), "模型看到的原始语料");
  const nested = { "保留 [[0]]": "Keep [[0]]", "第 [[0]] 步": "step [[0]]" };
  assert.equal(localizeRenderedText("保留 第 150 步", nested), "Keep step 150");
  const clauses = { "种子相同。": "The seeds match.", "最大差为 [[0]]。": "The maximum difference is [[0]]." };
  assert.equal(localizeRenderedText("种子相同。最大差为 0.2。", clauses), "The seeds match. The maximum difference is 0.2.");
});

test("English search can match a translated section heading", () => {
  const section = sectionSearchEntries.find(section => section.href === "architecture-variants.html#qsa-indexer");
  const title = "How is the QSA block indexer trained?";
  const search = createWikiSearch([], { [section.title]: title });
  assert.deepEqual(search(title)[0], { href: section.href, title, summary: "" });
});

test("reproduction comments can change language while the command and its input stay intact", () => {
  const content = '<pre>run-check --input "负样本" # 核对样本</pre><div lang="zh-CN" data-no-translate>负样本</div>';
  const markup = englishDocument(`<html lang="zh-CN"><head></head><body>${content}</body></html>`,
    { 核对样本: "Check the example" }, "data-tokenizer.html").markup;
  assert.match(markup, /run-check --input "负样本" # Check the example/);
  assert.match(markup, /<div lang="zh-CN" data-no-translate="">负样本<\/div>/);
});
