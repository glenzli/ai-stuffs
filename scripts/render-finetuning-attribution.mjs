const escapeHtml = value => String(value)
  .replaceAll("&", "&amp;")
  .replaceAll("<", "&lt;")
  .replaceAll(">", "&gt;")
  .replaceAll('"', "&quot;");

const percent = rate => percentFormat.format(rate);
const percentFormat = new Intl.NumberFormat("zh-CN", {
  style: "percent", minimumFractionDigits: 1, maximumFractionDigits: 1,
});
const signed = new Intl.NumberFormat("zh-CN", {
  minimumFractionDigits: 2, maximumFractionDigits: 2, signDisplay: "exceptZero",
});
const pp = rate => signed.format(rate * 100);
const count = value => value.toLocaleString("zh-CN");

function table(id, label, headers, rows) {
  return "<div class=\"compare-wrap\" tabindex=\"0\" role=\"region\" aria-label=\"" + escapeHtml(label) + "\">" +
    "<table id=\"" + id + "\"><thead><tr>" +
    headers.map(header => "<th scope=\"col\">" + escapeHtml(header) + "</th>").join("") +
    "</tr></thead><tbody>" + rows.map(([name, ...cells]) =>
      "<tr><th scope=\"row\">" + escapeHtml(name) + "</th>" +
      cells.map(cell => "<td>" + escapeHtml(cell) + "</td>").join("") + "</tr>"
    ).join("") + "</tbody></table></div>";
}

export function renderFinetuningAttribution(report) {
  if (report?.schema !== "finetuning-attribution-v1" || report.status !== "passed" ||
      report.run_mode !== "full" || !Array.isArray(report.seeds) || report.seeds.length < 2) {
    throw new Error("Missing complete fine-tuning attribution evidence");
  }
  const { design, seeds, aggregate } = report;
  const training = seeds[0].cells.C1F1.training;
  const splitNames = {
    recall: "原问法", paraphrase: "改写问法", seen_pair: "已见组合", unseen_pair: "未见组合",
    attribution_target_paraphrase: "归因目标实体的改写问法",
  };
  const armNames = {
    base: "共用底座",
    C0F0: "旧事实、旧格式", C0F1: "旧事实、新格式",
    C1F0: "新事实、旧格式", C1F1: "新事实、新格式",
  };
  const mainMetrics = [
    ["paraphrase", "legacy_content", "旧事实 · 改写"],
    ["recall", "revised_content", "新事实 · 原问法"],
    ["paraphrase", "revised_content", "新事实 · 改写"],
    ["seen_pair", "revised_content", "新事实 · 已见组合"],
    ["unseen_pair", "revised_content", "新事实 · 未见组合"],
    ["paraphrase", "revised_format", "新格式 · 改写"],
    ["unseen_pair", "revised_format", "新格式 · 未见组合"],
  ];
  const mainTable = table("ft-factor-table", "事实与格式的配对对照",
    ["训练条件", ...mainMetrics.map(metric => metric[2])],
    Object.entries(armNames).map(([arm, title]) => [title, ...mainMetrics.map(([split, metric]) =>
      percent(aggregate.mean_rates[split][arm][metric]))]));
  const bySeedTable = table("ft-seed-table", "各训练种子的事实与格式正确计数",
    ["训练条件与 seed", ...mainMetrics.map(metric => metric[2])],
    seeds.flatMap(seed => Object.entries(armNames).map(([arm, title]) => {
      const { evaluation } = arm === "base" ? seed.base : seed.cells[arm];
      return [title + " · " + seed.seed, ...mainMetrics.map(([split, metric]) =>
        evaluation[split][metric].correct + " / " + evaluation[split].n)];
    })));
  const newFactsPairGap = aggregate.mean_rates.unseen_pair.C1F1.revised_content -
    aggregate.mean_rates.seen_pair.C1F1.revised_content;

  const contrastRows = ["paraphrase", "unseen_pair"].flatMap(split => {
    const cells = aggregate.mean_rates[split];
    return [["revised_content", "新事实"], ["revised_format", "新格式"]].map(([metric, title]) => {
      const { content_main_effect, format_main_effect, interaction } = aggregate.factorial_effects[split][metric];
      return [splitNames[split] + " · " + title,
        pp(cells.C1F0[metric] - cells.C0F0[metric]), pp(cells.C1F1[metric] - cells.C0F1[metric]),
        pp(content_main_effect), pp(format_main_effect), pp(interaction)];
    });
  });
  const contrastTable = table("ft-contrast-table", "事实与格式的效应和交互",
    ["评估切片与指标", "旧格式下加入新事实", "新格式下加入新事实", "事实主效应", "格式主效应", "交互项"], contrastRows);

  const comparisonSplits = ["attribution_target_paraphrase", "paraphrase", "unseen_pair"];
  const replacementRows = comparisonSplits.flatMap(split =>
    aggregate.replacement_revised_content[split].seeds.map(row => [
      splitNames[split] + " · " + row.seed, percent(row.reference), percent(row.high),
      row.random_rates.map(percent).join(" / "), pp(row.high_minus_random_mean),
    ]));
  const replacementTable = table("ft-replacement-table", "替换训练样本后重训的逐种子比较",
    ["评估切片与 seed", "原训练集", "替换梯度高分组", "三组匹配随机替换", "高分组减随机组均值（百分点）"], replacementRows);
  const replacementMeans = comparisonSplits.map(split =>
    [splitNames[split], pp(aggregate.replacement_revised_content[split].mean_high_minus_reference),
      pp(aggregate.replacement_revised_content[split].mean_high_minus_random)]);
  const replacementSummary = table("ft-replacement-summary", "训练样本替换的平均差值",
    ["评估切片", "高分组减原训练集（百分点）", "高分组减随机组均值（百分点）"], replacementMeans);

  const patchNames = {
    recipient: "受体原始前向", donor: "供体原始前向", first_block: "同题供体 · 首块",
    last_block: "同题供体 · 末块", other_entity: "其他实体供体 · 末块",
    earlier_position: "同题供体 · 末块较早位置", identity: "受体自身 · 末块",
  };
  const patchTable = table("ft-patch-table", "激活替换后的新旧标签 logit 差",
    ["前向或干预", ...seeds.map(row => "Seed " + row.seed), "新标签 logit 更高的题数"],
    Object.entries(patchNames).map(([key, title]) => [title,
      ...seeds.map(row => signed.format(row.patch.mean_margin[key])),
      seeds.reduce((total, row) => total + row.patch.positive_margin[key], 0) + " / " +
      seeds.reduce((total, row) => total + row.patch.n, 0)]));
  const maxControlError = Math.max(...seeds.flatMap(row => Object.values(row.patch.control_max_logit_error)));
  const maxGradientError = Math.max(...seeds.map(row => row.attribution.finite_difference.absolute_error));

  const config = design.model;
  const replacement = design.attribution;
  const seedList = seeds.map(row => row.seed).join("、");
  return [
    "<div class=\"prose\">",
    "<p>每组使用同一结构的 decoder，" + config.depth + " 层、宽度 " + config.width + "、每层 " +
      config.heads + " 个注意力头，共 " + count(report.parameter_count) + " 个参数。种子为 " + seedList +
      "。每个底座用旧事实预训练 " + count(seeds[0].base.training.updates) + " 步。四个微调条件各用 " +
      count(training.examples) + " 条记录、" + count(training.updates) + " 次 AdamW 更新和 " +
      count(training.supervised_tokens) + " 个监督 token。种子内复用底座权重与样本顺序，优化器在分叉时重新初始化。</p>",
    "<p>旧事实是实体到标签的平衡映射。底座训练完毕后，再为同一批实体随机生成新映射，每个实体的标签都更换，且旧标签到新标签不存在一一对应。两种回答格式用 <code>line … end-line</code> 或 <code>record … end-record</code> 包住等量的内容 token，两个因素交叉组合。</p>",
    "<p>评估用未经约束的贪心生成，最长五个 token，遇到 EOS 停止。内容分抽出标签按顺序评分，格式分另外检查外层标记、合法位置和 EOS。原问法参与微调。改写问法出现在底座训练中，微调数据留出该模板。未见组合的实体在训练中各自出现过，这一对实体的两种顺序都留出。表中百分比按种子等权平均。</p>",
    "</div>",
    mainTable,
    "<p class=\"experiment-note\">在新事实、新格式组，未见组合的内容分减去已见组合的内容分为 " +
      pp(newFactsPairGap) + " 个百分点。这两组使用相同的双实体模板和计分规则，区别在于实体配对是否在训练中出现。</p>",
    "<details><summary>展开各 seed 的原始正确计数</summary>" + bySeedTable + "</details>",
    "<details><summary>展开事实与格式的配对效应（百分点）</summary>" + contrastTable + "</details>",
    "<h3>替换数据后重训，检查梯度排序</h3>",
    "<div class=\"prose\"><p>以共用底座为参数点，用开发模板上首个标签的平均交叉熵梯度，给 " +
      seeds[0].attribution.candidate_count + " 条候选单实体记录排序。每条记录的得分是开发梯度与「新标签记录的梯度减去旧标签替换记录的梯度」的内积，回答格式保持相同。正得分表示一小步 SGD 中，换回旧标签预计会增加开发损失。最大有限差分绝对误差为 " +
      maxGradientError.toExponential(2) + "。</p><p>在新事实、新格式的训练集中，把梯度高分的 " +
      replacement.replaced_records + " 条记录换回旧标签，另做 " + replacement.random_draws +
      " 次匹配随机替换。随机组保留各模板的替换数和每个实体被选中的次数分布。各组从同一底座用相同步数、监督 token 和批次顺序重训。归因目标行使用开发实体和独立的改写模板。表格同时报告替换前与匹配随机组，两种比较回答不同的问题。</p></div>",
    replacementSummary,
    "<details><summary>展开逐种子与各次匹配随机替换</summary>" + replacementTable + "</details>",
    "<h3>用同题激活替换检验前向效应</h3>",
    "<div class=\"prose\"><p>旧事实、新格式模型作受体，新事实、新格式模型作供体。在改写问法后给两个模型同一个新格式开头，从供体取指定块后的残差向量，覆盖受体同一位置，接着运行受体的剩余计算。读数是下一 token 的「新标签 logit 减旧标签 logit」，零为两者等分界点。</p><p>同模型替换和末块较早位置替换的最大 logit 偏差为 " +
      maxControlError.toExponential(2) + "。异实体供体在相同位置替换，用来检查效果对具体内容的依赖。完整报告保留逐题读数，可与真实自由生成的内容分配对查看。</p></div>",
    patchTable,
    "<p class=\"experiment-note\">这个干预使用指定的回答前缀和整条残差向量。证据范围到这一位置对下一标签的局部影响，向量中哪些成分在原模型里承担作用还要继续检验。</p>",
  ].join("\n");
}
