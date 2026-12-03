import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import path from "node:path";
import { parse } from "parse5";
import { verifyExperimentSources } from "./experiment-sources.mjs";
import { renderModelEditing } from "./render-model-editing.mjs";

const source = (await verifyExperimentSources()).find(entry => entry.id === "model-editing");
const report = source.reportData;
const outputPath = path.dirname(source.report.path);
const rows = (await readFile(path.join(outputPath, "evaluation.jsonl"), "utf8"))
  .trimEnd().split("\n").map(line => JSON.parse(line));
const document = parse(await readFile("dist/model-editing.html", "utf8"));
const arms = ["unedited", "unconstrained", "exact_protection"];
const groups = ["target_recall", "target_paraphrase", "target_unseen_pair", "other_recall",
  "other_paraphrase", "other_unseen_pair"];

function find(node, predicate) {
  if (predicate(node)) return node;
  for (const child of node.childNodes || []) {
    const match = find(child, predicate);
    if (match) return match;
  }
}

function text(node) {
  return node.nodeName === "#text" ? node.value : (node.childNodes || []).map(text).join("");
}

function tableRows(id) {
  const table = find(document, node => node.attrs?.some(attr => attr.name === "id" && attr.value === id));
  assert.ok(table, id);
  const body = table.childNodes.find(node => node.tagName === "tbody");
  return body.childNodes.filter(node => node.tagName === "tr").map(row =>
    row.childNodes.filter(node => node.tagName === "td").map(text));
}

test("the page distinguishes free-generation content and EOS across every group and edit", () => {
  const tableFor = { content: "edit-generation", eos: "edit-eos" };
  for (const [metric, id] of Object.entries(tableFor)) {
    const expected = groups.map(group => arms.map(arm => {
      const selected = rows.filter(row => row.group === group && row.arm === arm);
      return selected.filter(row => row.scores[metric]).length + " / " + selected.length;
    }));
    assert.deepEqual(tableRows(id), expected);
  }
});

test("the page exposes the saved fixed-key effects and paired free-generation example", () => {
  assert.deepEqual(tableRows("edit-geometry").map(row => row.slice(-3)), report.seeds.map(seed => [
    seed.edits.exact_protection.frobenius_ratio_to_unconstrained.toFixed(2),
    seed.edits.exact_protection.protected_max_abs_logit_change.toExponential(2),
    seed.target.readouts.exact_protection.top_token,
  ]));

  const first = report.seeds[0];
  const expected = arms.map(arm => [rows.find(row =>
    row.seed === first.seed && row.probe_id === first.target.probe_id && row.arm === arm).output.join(" ")]);
  assert.deepEqual(tableRows("edit-example"), expected);
});

test("an unverified generation file cannot be used for the example", async () => {
  const modified = structuredClone(source);
  modified.reportData.raw_files["evaluation.jsonl"].sha256 = "0".repeat(64);
  await assert.rejects(renderModelEditing(modified), /Evidence identity mismatch/);
});
