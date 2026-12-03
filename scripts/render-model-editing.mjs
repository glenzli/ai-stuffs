import path from "node:path";
import { checkAsset } from "./experiment-bundles.mjs";

const escapeHtml = value => String(value)
  .replaceAll("&", "&amp;")
  .replaceAll("<", "&lt;")
  .replaceAll(">", "&gt;")
  .replaceAll('"', "&quot;");

const arms = {
  unedited: "编辑前",
  unconstrained: "单点秩一编辑",
  exact_protection: "带精确保留约束的秩一编辑",
};
const groups = {
  target_recall: "目标事实 · 原问法",
  target_paraphrase: "目标事实 · 改写问法",
  target_unseen_pair: "含目标的未见组合",
  other_recall: "其他旧事实 · 原问法",
  other_paraphrase: "其他旧事实 · 改写问法",
  other_unseen_pair: "其他未见组合",
};

function table(id, label, headers, rows) {
  const head = headers.map(header => "<th scope=\"col\">" + escapeHtml(header) + "</th>").join("");
  const body = rows.map(([name, ...cells]) => "<tr><th scope=\"row\">" + escapeHtml(name) + "</th>" +
    cells.map(cell => "<td>" + escapeHtml(cell) + "</td>").join("") + "</tr>").join("");
  return "<div class=\"compare-wrap\" tabindex=\"0\" role=\"region\" aria-label=\"" + escapeHtml(label) + "\">" +
    "<table id=\"" + id + "\"><thead><tr>" + head + "</tr></thead><tbody>" + body + "</tbody></table></div>";
}

export async function renderModelEditing(experiment) {
  const report = experiment?.reportData;
  if (report?.schema !== "model-editing-v1" || report.status !== "passed" ||
      !Array.isArray(report.seeds) || report.seeds.length < 2) {
    throw new Error("Missing complete weight-editing evidence");
  }
  const { design, seeds, aggregate } = report;
  const predictions = await checkAsset({
    ...report.raw_files["evaluation.jsonl"],
    path: path.join(path.dirname(experiment.report.path), "evaluation.jsonl"),
  });
  const displayedSeed = seeds[0];
  const example = predictions.toString("utf8").trimEnd().split("\n").map(line => JSON.parse(line))
    .filter(row => row.seed === displayedSeed.seed && row.probe_id === displayedSeed.target.probe_id && row.group === "target_recall");
  if (example.length !== Object.keys(arms).length || !Object.keys(arms).every(arm => example.some(row => row.arm === arm))) {
    throw new Error("Incomplete saved generation example");
  }

  const score = (measure, metric) => measure[metric].correct + " / " + measure.n;
  const generationTable = table("edit-generation", "各组自由生成的内容得分",
    ["问题组", ...Object.values(arms)],
    Object.entries(groups).map(([group, label]) => [label, ...Object.keys(arms).map(arm =>
      score(aggregate.evaluation[arm][group], "content"))]));
  const eosTable = table("edit-eos", "各组自由生成的结束符命中数",
    ["问题组", ...Object.values(arms)],
    Object.entries(groups).map(([group, label]) => [label, ...Object.keys(arms).map(arm =>
      score(aggregate.evaluation[arm][group], "eos"))]));
  const geometryTable = table("edit-geometry", "逐种子的目标读出与保护空间效应",
    ["Seed", "标签变化", "目标键在保护空间外的比例", "精确保留 / 单点的权重增量范数比",
      "精确保留的其他固定键最大 logit 变化", "精确保留后目标键的最高 logit 标签"],
    seeds.map(seed => [
      seed.seed, seed.target.legacy_code + " → " + seed.target.new_code,
      (100 * seed.key_geometry.relative_residual_norm).toFixed(3) + "%",
      seed.edits.exact_protection.frobenius_ratio_to_unconstrained.toFixed(2),
      seed.edits.exact_protection.protected_max_abs_logit_change.toExponential(2),
      seed.target.readouts.exact_protection.top_token,
    ]));
  const exampleTable = table("edit-example", "同一问题下保存的三种生成",
    ["条件", "实际生成 token"],
    Object.entries(arms).map(([arm, label]) => [label, example.find(row => row.arm === arm).output.join(" ")]));

  const normRange = aggregate.edits.exact_protection.frobenius_ratio_to_unconstrained;
  const maxLogitChange = aggregate.edits.exact_protection.protected_max_abs_logit_change.max;
  const protectedCount = seeds.reduce((total, seed) => total + seed.key_geometry.protected_key_count, 0);
  const restoredError = Math.max(...seeds.map(seed => seed.restoration.max_abs_teacher_forced_logit_change));
  const newLabelWins = seeds.filter(seed =>
    seed.target.readouts.exact_protection.top_token === seed.target.new_code).length;
  const seedList = seeds.map(seed => seed.seed).join("、");
  const prompt = example[0].prompt.join(" ");
  const expected = example[0].desired_output.join(" ");
  return [
    "<div class=\"prose\"><p>三个条件使用固定种子 " + escapeHtml(seedList) + "，各在 CPU 上用 float64 读出。目标实体为 <code>" +
      escapeHtml(design.target) + "</code>。两种编辑都把目标键上的新标签 logit 设为原最大值加 " +
      escapeHtml(design.chosen_logit_bonus) + "。保护空间由各种子的其余原问法在同一答案前缀处的键张成，合计 " +
      protectedCount + " 个固定位置。</p>",
    "<p>自由生成从完整问题开始，贪心取词，最多五个 token，遇 EOS 停止。内容得分按顺序比较回答中的事实标签。改写问法在底座训练中出现，并在微调时留出。未见组合的两个实体各自出现过，训练时留出了这一对的两种顺序。</p></div>",
    generationTable,
    "<details><summary>展开自由生成的 EOS 命中数</summary>" + eosTable + "</details>",
    "<h3>同一个答案位置上的精度与代价</h3>",
    "<div class=\"prose\"><p>在给定正确前缀的目标位置，精确保留编辑使新标签在 " + newLabelWins + " / " + seeds.length +
      " 个种子中取得最高 logit。它在所选保护键上的最大绝对 logit 变化为 " + maxLogitChange.toExponential(2) +
      "。为同时满足两项约束，增量范数是单点编辑的 " + normRange.min.toFixed(1) + "–" + normRange.max.toFixed(1) +
      " 倍。恢复输出头后，复测这些固定位置的最大绝对 logit 变化为 " + restoredError.toExponential(2) + "。</p></div>",
    geometryTable,
    "<h3>沿着一次真实生成读出失败</h3>",
    "<p>种子 " + escapeHtml(displayedSeed.seed) + " 的原问法 <code>" + escapeHtml(prompt) +
      "</code>，期望回答 <code>" + escapeHtml(expected) + "</code>。</p>",
    exampleTable,
    "<p class=\"experiment-note\">固定前缀的保护只约束这些键。模型从头自由生成时，每个位置都用同一个输出头，" +
      "很小的保护位置误差和很大的其他位置扰动可以同时出现。这个实验可以直接对照两种读出的范围。</p>",
  ].join("\n");
}
