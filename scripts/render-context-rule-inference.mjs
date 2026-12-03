const conditionNames = {
  ambiguous: "三例同一输入",
  supports_plus: "前两例都支持 +1",
  supports_minus: "前两例都支持 −1",
  split_evidence: "前两例各支持一条规则",
  split_reversed: "交换这两例的顺序",
};
const percentage = value => `${(100 * value).toFixed(2)}%`;
const points = value => `${(100 * value).toFixed(2)} 个百分点`;
const decimal = value => value.toFixed(3);
const integer = value => value.toLocaleString("en-US");
const ratio = (count, n) => `${integer(count)} / ${integer(n)}`;

function table(id, label, columns, rows) {
  return `<div id="${id}" class="compare-wrap" tabindex="0" role="region" aria-label="${label}">
    <table class="research-compact-table">
      <thead><tr>${columns.map(column => `<th scope="col">${column}</th>`).join("")}</tr></thead>
      <tbody>${rows.map(([label, ...cells]) => `<tr><th scope="row">${label}</th>${cells.map(cell => `<td>${cell}</td>`).join("")}</tr>`).join("")}</tbody>
    </table>
  </div>`;
}

export function renderContextRuleInference(report) {
  if (report?.schema !== "context-rule-inference-v1" || report.status !== "passed" || report.seeds?.length !== 3) {
    throw new Error("Missing verified report for context-rule-inference-v1");
  }
  const { design, aggregate: { models, paired_prior: prior } } = report;
  const arms = Object.keys(design.plus_prior_weights);
  const priorLabel = arm => `P(+1) = ${percentage(design.plus_prior_weights[arm] / design.prior_denominator)}`;
  const conditionRows = arms.flatMap(arm => design.conditions.map(condition => {
    const value = models[arm].conditions[condition];
    return [`${priorLabel(arm)} · ${conditionNames[condition]}`,
      percentage(value.model_plus_mass), percentage(value.bayes_plus_mass),
      ratio(value.top_matches_bayes, value.n), decimal(value.mean_tv), decimal(value.mean_excess_log_loss),
      ratio(value.top_copies_any_demo, value.n)];
  }));
  const pairedRows = arms.map(arm => {
    const { paired_evidence: evidence, paired_order: order } = models[arm];
    return [priorLabel(arm), points(evidence.model_plus_shift), points(evidence.bayes_plus_shift),
      ratio(evidence.both_top_choices_match, evidence.n), decimal(order.model_mean_tv), decimal(order.bayes_mean_tv)];
  });
  const seedRows = report.seeds.flatMap(({ seed, fit, models }) => arms.map(arm => {
    const { conditions, paired_evidence: evidence, paired_order: order } = models[arm];
    return [`${seed} · ${priorLabel(arm)}`, `${decimal(fit[arm].initial_ce)} → ${decimal(fit[arm].final_ce)}`,
      percentage(conditions.ambiguous.model_plus_mass), points(evidence.model_plus_shift), decimal(order.model_mean_tv)];
  }));
  const lookupHits = arms.reduce((total, arm) => total + design.conditions.reduce(
    (n, condition) => n + models[arm].conditions[condition].lookup_matches_bayes, 0), 0);
  const lookupN = arms.reduce((total, arm) => total + design.conditions.reduce(
    (n, condition) => n + models[arm].conditions[condition].n, 0), 0);

  return `<p>每个训练组有 ${integer(design.parameter_count)} 个参数，做 ${integer(design.updates)} 次 AdamW 更新，处理 ${integer(design.input_tokens)} 个输入 token 和 ${integer(design.supervised_tokens)} 个监督 token。读出时每个检查点只运行前向计算。</p>
    <h3>模型与精确贝叶斯的逐条件比较</h3>
    ${table("context-rule-inference-results", "训练先验、示例证据与精确贝叶斯的比较", ["训练先验与提示",
      "模型给正斜率答案的概率", "贝叶斯给正斜率答案的概率", "首选与贝叶斯一致", "平均 TV", "额外对数损失（nat）",
      "首选等于任一示例答案"], conditionRows)}
    <p class="source-note">将三个种子对同一批提示的读出合并。TV 是模型与贝叶斯两种分布绝对差之和的一半。额外对数损失以贝叶斯分布作答案分布，等于 KL(贝叶斯 ‖ 模型)。复制基线先匹配查询输入，找不到就复制最后一例的输出。它与贝叶斯首选相同的读出为 ${ratio(lookupHits, lookupN)}。</p>
    <h3>配对改变训练先验、示例标签和顺序</h3>
    <p>三例都取同一个输入时，对同一批提示，把训练先验从 ${priorLabel("minus_prior")} 提高到 ${priorLabel("plus_prior")}。模型给正斜率答案的概率平均变化 ${points(prior.model_plus_shift)}，贝叶斯的变化是 ${points(prior.bayes_plus_shift)}。共 ${integer(prior.n)} 个配对读出。</p>
    ${table("context-rule-inference-pairs", "配对证据与配对换序的固定权重读出", ["训练先验",
      "模型的证据效应", "贝叶斯的证据效应", "换证据后两次首选都正确", "换序 TV（模型）", "换序 TV（贝叶斯）"], pairedRows)}
    <p class="source-note">证据效应只替换前两例的输出，计算两例从支持 −1 变为支持 +1 后，正斜率答案概率的平均差。换序 TV 比较证据一正一负时，仅交换前两例所得到的分布。</p>
    <details><summary>按种子查看训练分布抽样损失和配对读出</summary>
      ${table("context-rule-inference-seeds", "各种子的损失、先验与示例读出", ["种子与训练先验",
        "交叉熵（初始化 → 末步）", "同输入时模型给正斜率答案的概率", "模型的证据效应", "换序 TV（模型）"], seedRows)}
    </details>`;
}
