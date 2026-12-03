const escapeHtml = value => String(value)
  .replaceAll("&", "&amp;")
  .replaceAll("<", "&lt;")
  .replaceAll(">", "&gt;")
  .replaceAll('"', "&quot;");

const armLabels = {
  base_greedy: "底座贪心",
  rl_greedy: "RL 贪心",
  sparse: "按同前缀分歧替换",
  opening: "仅首步尝试替换",
  random_position: "仅随机一步尝试替换",
};

const percent = rate => (100 * rate).toFixed(1) + "%";
const countRate = (count, n) => count + " / " + n + "（" + percent(count / n) + "）";

function table(id, label, headers, rows) {
  const head = headers.map(header => '<th scope="col">' + escapeHtml(header) + "</th>").join("");
  const body = rows.map(([name, ...cells]) => '<tr><th scope="row">' + escapeHtml(name) + "</th>" +
    cells.map(cell => "<td>" + escapeHtml(cell) + "</td>").join("") + "</tr>").join("");
  return '<div class="compare-wrap" tabindex="0" role="region" aria-label="' + escapeHtml(label) +
    '"><table class="research-compact-table" id="' + id + '"><thead><tr>' + head +
    "</tr></thead><tbody>" + body + "</tbody></table></div>";
}

export function renderRlCriticalDecisions(report) {
  if (report?.schema !== "rl-critical-decisions-v1" || report.status !== "passed" ||
      report.runtime?.device !== "cpu" || report.seeds?.length !== 3) {
    throw new Error("Missing complete RL critical decisions evidence");
  }
  const { design, seeds, aggregate, pilot, example } = report;
  const { n, arms, probability, budget_curve: budgetCurve } = aggregate;
  const base = arms.base_greedy;
  const sparse = arms.sparse;
  const horizon = design.horizon;
  const seedList = seeds.map(row => row.seed).join("、");
  const decoding = table("rl-decision-decoding", "不同解码策略的逐题通过率与成本",
    ["解码", "关卡与终点均正确", "终点正确", "实际替换次数", "轮均前向 · 底座 + RL", "轮均终点评分"],
    Object.entries(armLabels).map(([name, label]) => {
      const arm = arms[name];
      const swaps = name.endsWith("greedy") ? "—" : arm.decisions_swapped;
      return [label, countRate(arm.valid, n), countRate(arm.endpoint, n), swaps,
        arm.calls.base + " + " + arm.calls.rl, arm.calls.verifier];
    }));
  const outcomes = table("rl-decision-seeds", "逐种子训练与留出评估",
    ["种子", "底座通过", "RL 通过", "按分歧替换后通过", "前 20 → 末 20 次更新的平均奖赏", "两跳特征权重 · 底座 → RL"],
    seeds.map(({ seed, summary, training }) => [
      seed, countRate(summary.arms.base_greedy.valid, summary.n), countRate(summary.arms.rl_greedy.valid, summary.n),
      countRate(summary.arms.sparse.valid, summary.n),
      percent(training.first_20_reward) + " → " + percent(training.last_20_reward),
      training.two_hop_weight.base.toFixed(2) + " → " + training.two_hop_weight.rl.toFixed(2),
    ]));
  const pilotTable = table("rl-decision-pilot", "单独试跑中的阈值选择",
    ["RL 首选动作的 logit 差阈值", "通过", "实际替换次数"],
    pilot.thresholds.map(row => [row.margin, countRate(row.valid, pilot.n), row.swaps]));

  const positionTable = table("rl-decision-positions", "单步反事实在各位置的成败",
    ["动作", "距下个目标的步数（含此步）", "底座与 RL 首选不同", "单换这步后转为通过", "单换这步后转为失败", "在线实际选中"],
    aggregate.position_audit.map(row => {
      const beforeCheckpoint = row.step <= design.checkpoint_depth;
      const deadline = beforeCheckpoint ? design.checkpoint_depth : horizon;
      return ["第 " + row.step + " 步", (deadline - row.step + 1) + "（" + (beforeCheckpoint ? "关卡" : "终点") + "）",
        row.disagreements, row.rescued, row.harmed, row.online_swaps];
    }));
  const selectedSteps = aggregate.position_audit.filter(row => row.online_swaps).map(row => row.step).join("、");

  const probabilityTable = table("rl-decision-mass", "穷举完整轨迹得到的成功概率质量",
    ["策略", "途中与终点都正确的概率", "终点正确的概率", "单题最小通过概率", "通过概率大于 0 的题次"],
    [["base", "底座"], ["rl", "RL"]].map(([name, label]) => [
      label, percent(probability[name].mean_valid_mass), percent(probability[name].mean_endpoint_mass),
      percent(probability[name].minimum_valid_mass), probability[name].graphs_with_positive_mass + " / " + n,
    ]));
  const searchTable = table("rl-decision-budget", "按相同策略前向次数比较搜索和重复采样",
    ["每题前向次数", "底座树搜索通过", "树搜索平均验收次数", "独立采样条数及验收次数", "底座采样 ≥1 次通过", "RL 采样 ≥1 次通过"],
    design.compute.budgets.map(budget => {
      const row = budgetCurve[budget];
      return [budget, countRate(row.base_tree_valid, n), row.base_tree_mean_verifier_calls.toFixed(2),
        budget / horizon, percent(row.sampling.base), percent(row.sampling.rl)];
    }));

  const equalBudget = sparse.calls.base + sparse.calls.rl;
  const equalTree = budgetCurve[equalBudget];
  const exampleHtml = example ? [
    '<details><summary>展开一条保存的成功替换轨迹</summary>',
    "<p>保存的种子 " + escapeHtml(example.seed) + "，题目 <code>" + escapeHtml(example.task_id) +
    "</code>。第 " + design.checkpoint_depth + " 步必须经过节点 " + escapeHtml(example.checkpoint) +
    "，末步须到达节点 " + escapeHtml(example.target) + "。同前缀替换发生在第 " +
    escapeHtml(example.swaps.join("、")) + " 步。</p>",
    table("rl-decision-example", "一次保存的底座、RL 与单步替换路线",
      ["策略", "动作", "从起点出发依次访问的节点", "完整通过"],
      Object.entries(example.paths).map(([name, path]) => [
        armLabels[name], path.actions.map(action => design.action_tokens[action]).join(" "),
        path.lanes.join(" → "), path.valid ? "通过" : "失败",
      ])),
    "</details>",
  ].join("\n") : "";

  return [
    '<p class="prose">固定种子 ' + escapeHtml(seedList) + " 各用同一批 " + design.train_graphs +
      " 张图训练，在同一批 " + design.held_out_graphs + " 张留出图上成对评估。下表合计 " + n +
      " 个「种子 × 图」结果。同一张图在三个种子中重复出现。</p>",
    "<h3>换少量动作能恢复多少贪心收益？</h3>",
    decoding,
    '<p class="prose">按同前缀分歧实际换了 ' + sparse.decisions_swapped + " / " + (n * horizon) +
      " 个生成位置（" + percent(sparse.decisions_swapped / (n * horizon)) + "）。对比底座的净增量为 " +
      (sparse.valid - base.valid) + " 题次" + (aggregate.gain_recovered === null ? "" :
        "，相当于 RL 贪心净增量的 " + percent(aggregate.gain_recovered)) + "。</p>",
    '<details><summary>展开逐种子结果与独立试跑</summary>' +
      "<p>每个正式种子使用 " + seeds[0].training.demonstration_tokens + " 个动作标签训练底座，再用 " +
      seeds[0].training.on_policy_trajectories + " 条新采样轨迹更新 RL 策略。试跑种子 " + design.pilot.policy_seed +
      " 使用另外 " + design.pilot.train_graphs + " 张训练图与 " + pilot.n +
      " 张评估图。按通过数选择阈值 " + pilot.selected + "，同分时优先实际替换次数少的条件，再取较高阈值。</p>" +
      outcomes + pilotTable + "</details>",
    "<h3>哪些前缀上的改动改变结果？</h3>",
    '<p class="prose">沿每条原底座轨迹逐步看两模型的首选。对每个分歧，单独换入 RL 动作，再由底座生成新后缀。表中转为通过和转为失败均与该题次原底座输出配对。</p>',
    positionTable,
    '<p class="prose">在线实际替换发生在第 ' + escapeHtml(selectedSteps) + " 步。离线随机对照在每条轨迹上与在线实验使用相同的实际替换次数。" +
      "在线换了一步时，离线从原底座轨迹的全部 " + "分歧中均匀选一步来换。对所有候选精确平均得到 " +
      percent(aggregate.audit_matched_expected_rate) + " 的通过率。该对照需要事先查出分歧、再分支重算后缀。</p>",
    exampleHtml,
    "<h3>相同前向预算下，底座能搜到多少？</h3>",
    '<p class="prose">同前缀替换每步都问两个模型。每题同为 ' + equalBudget + " 次策略前向时，底座树搜索通过 " +
      countRate(equalTree.base_tree_valid, n) + "，在线替换通过 " + countRate(sparse.valid, n) +
      "。两者每题平均验收 " + equalTree.base_tree_mean_verifier_calls.toFixed(2) + " 次与 " + sparse.calls.verifier + " 次。</p>",
    searchTable,
    '<p class="prose">完整采样一次需要 ' + horizon + " 次前向和 1 次整条路线的验收。</p>",
    probabilityTable,
  ].join("\n");
}
