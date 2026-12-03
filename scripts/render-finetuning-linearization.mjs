const armNames = { base: "底座", head_only: "只训输出头", tangent: "固定 Jacobian", nonlinear: "整网微调" };
const splitNames = { recall: "原问法", seen_pair: "已见组合", paraphrase: "改写问法", unseen_pair: "未见组合" };
const scoreNames = { forced_first_code: "给定前缀的首标签", content: "自由生成的内容", format: "自由生成的格式", exact: "内容且格式" };
const trainedArms = ["head_only", "tangent", "nonlinear"];
const heldOutSplits = ["paraphrase", "unseen_pair"];
const percent = new Intl.NumberFormat("zh-CN", { style: "percent", maximumFractionDigits: 1 });
const number = new Intl.NumberFormat("zh-CN");
const escapeHtml = value => String(value)
  .replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;").replaceAll('"', "&quot;");

function table(id, label, headers, rows) {
  return `<div class="compare-wrap" tabindex="0" role="region" aria-label="${escapeHtml(label)}">` +
    `<table class="research-compact-table" id="${id}"><thead><tr>` +
    headers.map(value => `<th scope="col">${escapeHtml(value)}</th>`).join("") +
    `</tr></thead><tbody>` + rows.map(([name, ...cells]) =>
      `<tr><th scope="row">${escapeHtml(name)}</th>` +
      cells.map(value => `<td>${escapeHtml(value)}</td>`).join("") + `</tr>`).join("") +
    `</tbody></table></div>`;
}

const relativeError = value => value < 1 ? percent.format(value) : `${value.toFixed(2)} 倍`;
const exponent = value => value.toExponential(2);
const mean = values => values.reduce((total, value) => total + value, 0) / values.length;
const minMax = (values, format) => `${format(Math.min(...values))} 至 ${format(Math.max(...values))}`;

export function renderFinetuningLinearization(report) {
  if (report?.schema !== "finetuning-linearization-v1" || report.status !== "passed" ||
      !Array.isArray(report.seeds) || report.seeds.length < 2) {
    throw new Error("Missing complete fine-tuning linearization evidence");
  }
  const { design, seeds, mean_evaluation: evaluation } = report;
  const first = seeds[0];
  const { fractions, prefix_token: prefix } = design.displacement;
  const fractionLabel = fraction => percent.format(fraction);
  const errorsAt = index => seeds.map(seed => seed.displacement.all_parameters[index].splits.all.relative_l2_error);
  const onePercent = fractions.indexOf(0.01);
  const maxHeadError = Math.max(...seeds.flatMap(seed =>
    seed.displacement.head_only.map(point => point.splits.all.max_absolute_error)));
  const maxInitialGradientError = Math.max(...seeds.map(seed => seed.training.first_gradient_relative_l2_error));
  const displacementTable = table("linearization-displacement-table", "检查点位移与一阶 logits 近似的误差",
    ["检查点位移比例", ...seeds.map(seed => `Seed ${seed.seed}`), "只移输出头的最大绝对误差"],
    fractions.map((fraction, index) => [fractionLabel(fraction), ...errorsAt(index).map(relativeError),
      exponent(Math.max(...seeds.map(seed => seed.displacement.head_only[index].splits.all.max_absolute_error)))]));
  const splitDisplacement = table("linearization-displacement-splits", "分题型与种子的误差",
    ["Seed 与检查点位移比例", "相对底座的参数位移", ...heldOutSplits.map(name => `${splitNames[name]}的相对误差`)],
    seeds.flatMap(seed => seed.displacement.all_parameters.map(point => [
      `${seed.seed} · ${fractionLabel(point.fraction)}`, percent.format(point.relative_parameter_distance),
      ...heldOutSplits.map(split => relativeError(point.splits[split].relative_l2_error)),
    ])));

  const lossTable = table("linearization-training-loss", "相同训练数据上的平均交叉熵",
    ["更新步数", ...trainedArms.map(arm => armNames[arm])],
    first.training.arms.tangent.trace.map(({ update }, index) => [number.format(update), ...trainedArms.map(arm =>
      mean(seeds.map(seed => seed.training.arms[arm].trace[index].ce)).toFixed(3))]));
  const finalLossTable = table("linearization-training-by-seed", "各种子的最终训练损失与参数位移",
    ["Seed 与训练分支", "最终训练交叉熵", "相对底座的参数位移"],
    seeds.flatMap(seed => trainedArms.map(arm => {
      const result = seed.training.arms[arm];
      return [`${seed.seed} · ${armNames[arm]}`, result.trace.at(-1).ce.toFixed(3),
        percent.format(result.relative_parameter_distance)];
    })));

  const scoreKeys = Object.keys(scoreNames);
  const evaluationTable = table("linearization-evaluation", "改写和未见组合的平均正确率",
    ["评估切片与分支", ...Object.values(scoreNames)],
    heldOutSplits.flatMap(split => Object.keys(armNames).map(arm => [
      `${splitNames[split]} · ${armNames[arm]}`, ...scoreKeys.map(score => percent.format(evaluation[arm][split][score])),
    ])));
  const countsTable = table("linearization-evaluation-by-seed", "各种子自由生成和首标签的正确计数",
    ["Seed、切片与分支", ...Object.values(scoreNames)],
    Object.keys(splitNames).flatMap(split => seeds.flatMap(seed => Object.keys(armNames).map(arm => {
      const counts = seed.evaluation[arm][split];
      return [`${seed.seed} · ${splitNames[split]} · ${armNames[arm]}`, ...scoreKeys.map(score => `${counts[score].correct} / ${counts.n}`)];
    }))));

  const pairCounts = arm => seeds.map(seed => seed.evaluation[arm].unseen_pair.content.correct).join("、");
  return [
    "<h3>沿已经发生的权重位移测误差</h3>",
    `<div class="prose"><p>用「新事实、新格式」checkpoint 减去底座，得到一条实际的权重位移。沿它取若干比例，在 ${first.displacement.all_parameters[0].splits.all.n} 道题上分别计算真实网络和底座一阶模型的 logit 变化。每道题都先给同一个新格式开头 <code>${escapeHtml(prefix)}</code>，取下一 token 的全词表 logits，并在词表维度减去均值。把各题坐标合在一起，残差的 L2 范数除以真实变化的 L2 范数。</p></div>`,
    displacementTable,
    `<p class="experiment-note">全参数方向在 ${fractionLabel(fractions[onePercent])} 位移处的相对误差为 ${minMax(errorsAt(onePercent), relativeError)}，完整位移处为 ${minMax(errorsAt(fractions.length - 1), relativeError)}。只移动输出头时，任一题目和词表坐标上的最大绝对误差为 ${exponent(maxHeadError)}，处在本次 float64 运算的舍入误差量级。</p>`,
    `<details><summary>展开参数位移及逐切片误差</summary>${splitDisplacement}</details>`,
    "<h3>从同一个底座实际训练三种模型</h3>",
    `<div class="prose"><p>每个种子的训练分支各用 ${number.format(first.training.examples)} 条记录，batch 大小为 ${number.format(design.batch_size)}。三组共用样本顺序和 ${number.format(first.training.updates)} 次 AdamW 更新，学习率 ${design.optimizer.lr}，权重衰减 ${design.optimizer.weight_decay}。损失只在完整回答的监督位置计算，合计 ${number.format(first.training.supervised_tokens)} 个监督 token。只训输出头时可更新 ${number.format(first.training.arms.head_only.trainable_parameters)} 个参数，另两组各有 ${number.format(first.training.arms.tangent.trainable_parameters)} 个可更新坐标。</p><p>固定 Jacobian 分支在底座上计算 Jacobian–向量积，方向由可训练的虚拟权重给出。优化器在从底座初始化的虚拟权重上计算权重衰减。首个 batch 的整网梯度与固定 Jacobian 梯度的相对 L2 误差在各种子中最大为 ${exponent(maxInitialGradientError)}。表中是指定步数后的整个训练集交叉熵，按种子等权平均。</p></div>`,
    lossTable,
    `<details><summary>展开逐种子的最终损失和参数位移</summary>${finalLossTable}</details>`,
    "<h3>改写问法与未见组合能答对多少？</h3>",
    `<div class="prose"><p>改写问法在底座阶段用过，微调留出该模板。未见组合包含两个已有实体，这一对从未在底座训练或微调中共同出现。首标签指标给定 <code>${escapeHtml(prefix)}</code> 作为回答开头，检查下一 token 是否是首个新标签。自由生成从问题开始，最多生成 ${design.evaluation.generation_limit} 个 token，遇到 EOS 停止。内容要求标签及顺序正确，格式检查标记、有效位置和 EOS。</p></div>`,
    evaluationTable,
    `<p class="experiment-note">未见组合中，每个种子各有 ${first.evaluation.tangent.unseen_pair.n} 题。按种子 ${seeds.map(seed => seed.seed).join("、")} 的顺序，固定 Jacobian 各答对 ${pairCounts("tangent")} 题，整网各答对 ${pairCounts("nonlinear")} 题。只训输出头的平均格式正确率为 ${percent.format(evaluation.head_only.unseen_pair.format)}，组合内容正确率为 ${percent.format(evaluation.head_only.unseen_pair.content)}。</p>`,
    `<details><summary>展开包含原问法和已见组合的完整正确计数</summary>${countsTable}</details>`,
  ].join("\n");
}
