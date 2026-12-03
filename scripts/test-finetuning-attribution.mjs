import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { parse } from "parse5";
import { verifyExperimentSources } from "./experiment-sources.mjs";

const source = (await verifyExperimentSources()).find(entry => entry.id === "finetuning-attribution");
const { seeds } = source.reportData;
const html = await readFile("dist/finetuning-attribution.html", "utf8");
const document = parse(html);

function find(node, predicate) {
  if (predicate(node)) return node;
  for (const child of node.childNodes || []) {
    const match = find(child, predicate);
    if (match) return match;
  }
}

function text(node) {
  if (node.nodeName === "#text") return node.value;
  return (node.childNodes || []).map(text).join("");
}

function tableRows(id) {
  const table = find(document, node => node.attrs?.some(attr => attr.name === "id" && attr.value === id));
  assert.ok(table, id);
  const body = table.childNodes.find(node => node.tagName === "tbody");
  return body.childNodes.filter(node => node.tagName === "tr").map(row =>
    row.childNodes.filter(node => node.tagName === "th" || node.tagName === "td").map(text));
}

const percent = new Intl.NumberFormat("zh-CN", {
  style: "percent", minimumFractionDigits: 1, maximumFractionDigits: 1,
});
function meanCellRate(cell, split, metric) {
  return seeds.reduce((total, row) => {
    const counts = row.cells[cell].evaluation[split];
    return total + counts[metric].correct / counts.n;
  }, 0) / seeds.length;
}

test("the published comparison scorers keep format, content, and unseen combinations distinct", () => {
  const rows = tableRows("ft-factor-table");
  assert.equal(rows.length, 5);
  assert.deepEqual(rows[4].slice(3), [
    meanCellRate("C1F1", "paraphrase", "revised_content"),
    meanCellRate("C1F1", "seen_pair", "revised_content"),
    meanCellRate("C1F1", "unseen_pair", "revised_content"),
    meanCellRate("C1F1", "paraphrase", "revised_format"),
    meanCellRate("C1F1", "unseen_pair", "revised_format"),
  ].map(value => percent.format(value)));
  assert.equal(rows[2][6], percent.format(meanCellRate("C0F1", "paraphrase", "revised_format")));
  const perSeed = tableRows("ft-seed-table");
  assert.equal(perSeed.length, 5 * seeds.length);
  for (const [index, seed] of seeds.entries()) {
    const { n, revised_content } = seed.cells.C1F1.evaluation.unseen_pair;
    assert.equal(perSeed[5 * index + 4][5], revised_content.correct + " / " + n);
  }
});

test("replacement and patch tables expose the saved control conditions", () => {
  const replacements = tableRows("ft-replacement-table");
  assert.equal(replacements.length, 3 * seeds.length);
  for (const [index, seed] of seeds.entries()) {
    const arms = seed.attribution.replacement_arms;
    const random = Object.keys(arms).filter(name => name.startsWith("replacement_random_"));
    assert.equal(random.length, source.reportData.design.attribution.random_draws);
    assert.equal(replacements[index][3], random.map(name =>
      percent.format(arms[name].evaluation.attribution_target_paraphrase.revised_content.rate)).join(" / "));
  }
  const patches = tableRows("ft-patch-table");
  const denominator = seeds.reduce((total, seed) => total + seed.patch.n, 0);
  for (const [name, key] of [
    ["同题供体 · 末块", "last_block"], ["其他实体供体 · 末块", "other_entity"],
    ["同题供体 · 末块较早位置", "earlier_position"], ["受体自身 · 末块", "identity"],
  ]) {
    const expected = seeds.reduce((total, seed) => total + seed.patch.positive_margin[key], 0);
    assert.equal(patches.find(row => row[0] === name).at(-1), expected + " / " + denominator);
  }
});
