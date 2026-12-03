import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import path from "node:path";
import test from "node:test";
import { parse } from "parse5";
import { checkAsset, checkChecksumFile } from "./experiment-bundles.mjs";
import { verifyExperimentSources } from "./experiment-sources.mjs";

const studies = await verifyExperimentSources();
const source = id => studies.find(study => study.id === id);
async function rows(study, file) {
  const body = await readFile(path.join(path.dirname(study.report.path), file), "utf8");
  return body.trim().split("\n").map(line => JSON.parse(line));
}
function elements(node, predicate) {
  return [...(predicate(node) ? [node] : []), ...(node.childNodes || []).flatMap(child => elements(child, predicate))];
}
const attr = (node, name) => node.attrs?.find(item => item.name === name)?.value;
const text = node => node.nodeName === "#text" ? node.value : (node.childNodes || []).map(text).join("");
async function renderedTable(slug, id) {
  const document = parse(await readFile(`dist/${slug}.html`, "utf8"));
  const matching = elements(document, node => attr(node, "id") === id);
  assert.equal(matching.length, 1);
  return elements(matching[0], node => node.tagName === "tbody")
    .flatMap(body => elements(body, node => node.tagName === "tr"))
    .map(row => row.childNodes.filter(node => ["td", "th"].includes(node.tagName)).map(text));
}

test("the published mechanism studies preserve their executed sources and raw evidence", async () => {
  for (const id of ["parameter-equivalence", "grokking", "reverse-facts", "finetuning-linearization",
    "context-rule-inference", "rl-critical-decisions", "reasoning-state-tracking"]) {
    const study = source(id);
    await checkAsset(study.source);
    await checkChecksumFile(study.source.path, study.bundle_root);
    await checkChecksumFile(study.checksums.path, path.dirname(study.report.path));
  }
});

test("a neuron permutation preserves the checkpoint function but its raw midpoint can change answers", async () => {
  const study = source("parameter-equivalence");
  const report = study.reportData;
  const evaluation = await rows(study, "evaluation.jsonl");
  assert.equal(evaluation.length, 3 * (24 + 24 + 48));
  for (const row of evaluation) {
    for (const arm of ["permuted", "aligned_midpoint"]) {
      assert.deepEqual(row.arms[arm].output, row.arms.original.output);
      assert.ok(row.arms[arm].max_logit_error <= report.design.logit_tolerance);
    }
  }
  const table = await renderedTable("model-artifacts", "parameter-equivalence-aggregate");
  for (const [index, arm] of report.design.arms.entries()) {
    const hits = evaluation.filter(row => row.arms[arm].exact).length;
    assert.equal(hits, report.aggregate[arm].all.correct);
    assert.equal(table[index][1], `${hits} / ${evaluation.length}`);
  }
  assert.ok(report.aggregate.unaligned_midpoint.all.correct < report.aggregate.original.all.correct);
  assert.ok(report.seeds.every(record => record.inverse_restores_state && record.relative_parameter_l2 > 0));
});

test("grokking chart shows each saved measurement and reports matched-size frequency interventions", async () => {
  const study = source("grokking");
  const report = study.reportData;
  const curveRows = await rows(study, "curve.jsonl");
  assert.equal(curveRows.length, report.design.steps.length * report.seeds.length);
  const ae = parse(await readFile("dist/grokking.html", "utf8"));
  const title = elements(ae, node => attr(node, "id") === "grokking-chart-title");
  assert.equal(title.length, 1);
  const diagram = elements(ae, node => node.tagName === "svg" && (attr(node, "aria-labelledby") || "").includes("grokking-chart-title"))[0];
  const curves = elements(diagram, node => node.tagName === "polyline");
  assert.equal(curves.length, 9);
  assert.ok(curves.every(curve => attr(curve, "points").split(" ").length === report.design.steps.length));
  const thresholds = await renderedTable("grokking", "grokking-thresholds");
  const ablations = await renderedTable("grokking", "grokking-ablation-results");
  const predictions = await rows(study, "final-predictions.jsonl");
  for (const [index, record] of report.seeds.entries()) {
    const { seed, curve, strong_modes: strong, weak_modes: weak, interventions } = record;
    assert.deepEqual(curveRows.filter(row => row.seed === seed).map(({ seed: _, ...point }) => point), curve);
    assert.equal(strong.length, report.design.mode_count);
    assert.equal(weak.length, strong.length);
    assert.ok(strong.every(frequency => !weak.includes(frequency)));
    const first = split => curve.find(point => point[split].hits / point[split].n >= 0.95);
    const fit = first("train"), generalize = first("test");
    assert.ok(fit.step < generalize.step);
    assert.equal(thresholds[index][1], fit.step.toLocaleString("en-US"));
    assert.equal(thresholds[index][3], generalize.step.toLocaleString("en-US"));
    assert.ok(curve.every(point => point.fourier.max_weight_identity_error < 1e-8));
    const unseen = predictions.filter(row => row.seed === seed && row.split === "test");
    assert.equal(unseen.length, report.design.test_size);
    assert.ok(interventions.find(row => row.arm === "drop_strong_modes").test.hits
      < interventions.find(row => row.arm === "drop_weak_modes").test.hits);
    for (const [armIndex, item] of interventions.entries()) {
      assert.equal(unseen.filter(row => row.predicted[item.arm] === row.target).length, item.test.hits);
      assert.equal(ablations[index * interventions.length + armIndex][2], `${item.test.hits} / ${unseen.length}`);
    }
  }
});

test("equal-budget reverse facts distinguish a direct answer from forward candidate likelihood", async () => {
  const study = source("reverse-facts");
  const report = study.reportData;
  const evaluation = await rows(study, "evaluation.jsonl");
  const data = await rows(study, "datasets.jsonl");
  const table = await renderedTable("reverse-facts", "reverse-facts-new-results");
  const entities = report.design.entities;
  for (const [index, dataset] of data.entries()) {
    const { seed, old, new: next, examples } = dataset;
    assert.equal(new Set(Object.values(old)).size, entities.length);
    assert.equal(new Set(Object.values(next)).size, entities.length);
    assert.ok(entities.every(name => old[name] !== next[name]));
    assert.equal(examples.forward_only.length, examples.bidirectional.length);
    for (let i = 0; i < examples.forward_only.length; i += 2) {
      assert.deepEqual(examples.forward_only[i], examples.forward_only[i + 1]);
      assert.deepEqual(examples.forward_only[i], examples.bidirectional[i]);
      assert.equal(examples.bidirectional[i + 1].label, examples.forward_only[i].prompt.at(-1));
    }
    const record = report.seeds[index];
    assert.equal(record.seed, seed);
    for (const key of ["updates", "epochs", "learning_rate", "supervised_tokens", "schedule_seed"]) {
      assert.equal(record.training.forward_only[key], record.training.bidirectional[key]);
    }
  }
  for (const [armIndex, arm] of report.design.arms.entries()) {
    for (const [variant, template] of ["primary", "paraphrase"].entries()) {
      const aggregate = report.aggregate[arm][template];
      const observed = evaluation.filter(row => row.arm === arm && row.variant === variant);
      const forward = observed.filter(row => row.direction === "forward");
      const reverse = observed.filter(row => row.direction === "reverse");
      const candidates = row => entities.toSorted((a, b) => row.candidate_logprobs[b] - row.candidate_logprobs[a]);
      for (const row of reverse) {
        assert.deepEqual(Object.keys(row.candidate_logprobs), entities);
        assert.ok(Object.values(row.candidate_logprobs).every(value => Number.isFinite(value) && value <= 0));
        const order = candidates(row);
        assert.equal(order[0], row.top_candidate);
        assert.equal(order.indexOf(row.new) + 1, row.rank_new);
      }
      const hitCounts = [forward.filter(row => row.scores_new.exact).length,
        reverse.filter(row => row.scores_new.exact).length, reverse.filter(row => row.rank_new === 1).length];
      assert.deepEqual(hitCounts, [aggregate.forward.new.exact, aggregate.reverse.new.exact, aggregate.reverse.new.top1]);
      assert.deepEqual(table[armIndex * 2 + variant].slice(1, 4), hitCounts.map(hits => `${hits} / ${reverse.length}`));
    }
  }
  const { forward_only: forward, bidirectional: both } = report.aggregate;
  assert.equal(forward.primary.reverse.new.exact, 0);
  assert.equal(forward.primary.reverse.new.top1, forward.primary.reverse.n);
  assert.equal(both.primary.reverse.new.exact, both.primary.reverse.n);
});
