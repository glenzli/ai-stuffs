const ratio = ({ correct, n }) => `${correct} / ${n}`;
const hits = ({ hits, n }) => ratio({ correct: hits, n });
const percent = value => `${(100 * value).toFixed(1)}%`;
const scientific = value => value === 0 ? "0" : value.toExponential(2);
const integer = value => value.toLocaleString("en-US");
const kinds = {
  original: "原 checkpoint", permuted: "只重排 MLP", unaligned_midpoint: "直接平均",
  aligned_midpoint: "逆置换对齐后平均", full: "完整模型", drop_strong_modes: "去掉最强频率",
  drop_weak_modes: "去掉最弱频率", keep_strong_modes: "仅保留最强频率与常数项",
  without_cross_term: "删除交叉项", base: "底座", forward_only: "仅正向微调", bidirectional: "双向微调",
};

function table(id, label, columns, rows) {
  return `<div id="${id}" class="compare-wrap" tabindex="0" role="region" aria-label="${label}">
    <table class="research-compact-table">
      <thead><tr>${columns.map(column => `<th scope="col">${column}</th>`).join("")}</tr></thead>
      <tbody>${rows.map(([row, ...cells]) => `<tr><th scope="row">${row}</th>${cells.map(cell => `<td>${cell}</td>`).join("")}</tr>`).join("")}</tbody>
    </table>
  </div>`;
}

function requireReport(report, schema) {
  if (report?.schema !== schema || report.status !== "passed" || report.seeds?.length !== 3) {
    throw new Error(`Missing verified report for ${schema}`);
  }
}

export function renderParameterEquivalence(report) {
  requireReport(report, "parameter-equivalence-v1");
  const armRows = report.design.arms.map(arm => {
    const { all, recall, paraphrase, unseen_pair: unseenPair } = report.aggregate[arm];
    return [kinds[arm], ratio(all), ratio(recall), ratio(paraphrase), ratio(unseenPair), scientific(all.max_logit_error)];
  });
  const seedRows = report.seeds.map(({ seed, relative_parameter_l2: distance, results }) => [
    seed, percent(distance), ...report.design.arms.map(arm => ratio(results[arm].all)),
  ]);
  return `<h3>在相同 288 道题上比较四组权重</h3>
    ${table("parameter-equivalence-aggregate", "参数重排和权重平均实测", ["权重", "完整生成", "原问法", "改写问法", "未见有序对", "最大绝对 logit 偏差"], armRows)}
    <p class="source-note">完整生成要求原标签、记录格式和 EOS 全部正确。Logit 偏差相对原 checkpoint，取相同记录前缀后一个位置、全词表的最大绝对差。</p>
    <details>
      <summary>按种子看距离与答案</summary>
      ${table("parameter-equivalence-seeds", "各 seed 的参数距离与生成", ["Seed", "重排前后的相对 L2 距离", ...report.design.arms.map(arm => kinds[arm])], seedRows)}
    </details>`;
}

function learningCurves(seeds, lastStep) {
  const lines = [
    { label: "训练准确率", stroke: "var(--ink)", dash: "", metric: point => point.train.hits / point.train.n },
    { label: "未见准确率", stroke: "var(--blue)", dash: "7 4", metric: point => point.test.hits / point.test.n },
    { label: "傅里叶投影能量占比", stroke: "var(--coral)", dash: "2 4", metric: point => point.fourier.energy_share },
  ];
  const stepX = step => 100 + 540 * Math.log1p(step / 30) / Math.log1p(lastStep / 30);
  const plotY = (index, value) => 49 + 109 * index + 70 * (1 - value);
  const ticks = [0, 50, 200, 600, 2000, 6000, lastStep];
  const legend = lines.map(({ label, stroke, dash }, index) => {
    const x = [100, 246, 391][index];
    return `<path d="M${x} 20h21" stroke="${stroke}" stroke-width="2.5" stroke-dasharray="${dash}"/>
      <text x="${x + 27}" y="24">${label}</text>`;
  });
  const panels = seeds.flatMap(({ seed, curve }, index) => {
    const grid = [1, 0.5, 0].map(value => {
      const y = plotY(index, value);
      return `<path d="M100 ${y}h540" stroke="var(--line)"/><text x="93" y="${y + 4}" text-anchor="end">${Math.round(value * 100)}%</text>`;
    });
    const paths = lines.map(({ metric, stroke, dash }) => {
      const points = curve.map(point => `${stepX(point.step).toFixed(2)},${plotY(index, metric(point)).toFixed(2)}`).join(" ");
      return `<polyline points="${points}" fill="none" stroke="${stroke}" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round" stroke-dasharray="${dash}"/>`;
    });
    return [`<text x="13" y="${plotY(index, 0.5) + 4}">Seed ${seed}</text>`, ...grid, ...paths];
  });
  return `<figure>
    <div class="compare-wrap" tabindex="0" role="region" aria-label="三组模加法训练曲线">
      <svg width="100%" viewBox="0 0 675 388" role="img" aria-labelledby="grokking-chart-title grokking-chart-desc" font-size="12" fill="var(--ink)">
        <title id="grokking-chart-title">三个种子的训练准确率、未见准确率与傅里叶投影能量</title>
        <desc id="grokking-chart-desc">每个面板横轴是训练步数，纵轴是三个比例。横轴用 ln(1+步数/30) 拉开早期测点。下表给出可比较的首次达标步数。</desc>
        ${legend.join("")}${panels.join("")}
        ${ticks.map(step => `<text x="${stepX(step)}" y="356" text-anchor="middle">${integer(step)}</text>`).join("")}
        <text x="370" y="381" text-anchor="middle">全批量更新步数</text>
      </svg>
    </div>
    <figcaption class="source-note">三个面板纵轴一致，横轴使用 ln(1 + 步数 / 30)。线段连接已保存的测点，完整数值见工件的 curve.jsonl。</figcaption>
  </figure>`;
}

export function renderGrokking(report) {
  requireReport(report, "grokking-v1");
  const first = (curve, split) => curve.find(point => point[split].hits / point[split].n >= 0.95);
  const stepOrDash = point => point ? integer(point.step) : "未达标";
  const last = report.design.steps.at(-1);
  const trajectories = report.seeds.map(({ seed, curve }) => {
    const fit = first(curve, "train");
    const end = curve.at(-1);
    return [seed, stepOrDash(fit), fit ? hits(fit.test) : "—", stepOrDash(first(curve, "test")),
      hits(end.test), percent(end.fourier.energy_share)];
  });
  const ablations = report.seeds.flatMap(record => record.interventions.map(({ arm, train, test }) =>
    [`${record.seed} · ${kinds[arm]}`, hits(train), hits(test)]));
  const frequencies = report.seeds.map(({ seed, strong_modes: strong, weak_modes: weak }) =>
    [seed, strong.join("、"), weak.join("、")]);
  const identityError = Math.max(...report.seeds.flatMap(({ curve }) => curve.map(point => point.fourier.max_weight_identity_error)));
  return {
    trajectory: `${learningCurves(report.seeds, last)}
      ${table("grokking-thresholds", "各 seed 的训练拟合、延迟泛化和傅里叶结构", ["Seed", "训练首次 ≥95%", "同一测点的未见题", "未见首次 ≥95%", "末步未见题", "末步投影能量"], trajectories)}
      <p class="source-note">首次达标指已保存的第一个达标测点。测试集每组 ${report.design.test_size} 个未见有序对。精确算式的带权傅里叶系数和全量 logits 的离散投影，所有测点最大绝对差 ${scientific(identityError)}。</p>`,
    intervention: `${table("grokking-ablation-results", "各 seed 的傅里叶干预与交叉项干预", ["Seed 与干预", "训练题", "未见题"], ablations)}
      <details><summary>末步各种子的已选频率</summary>
        ${table("grokking-frequencies", "各 seed 中傅里叶投影的强频与弱频", ["Seed", "最强的正频率", "最弱的正频率"], frequencies)}
      </details>`,
  };
}

export function renderReverseFacts(report) {
  requireReport(report, "reverse-facts-v1");
  const { aggregate: totals } = report;
  const reference = (group, field, metric) => ratio({ n: group.n, correct: group[field][metric] });
  const newRows = report.design.arms.flatMap(arm => ["primary", "paraphrase"].map(template => {
    const { forward, reverse } = totals[arm][template];
    return [`${kinds[arm]} · ${template === "primary" ? "主问法" : "改写"}`, reference(forward, "new", "exact"),
      reference(reverse, "new", "exact"), reference(reverse, "new", "top1"),
      reverse.new.mean_reciprocal_rank.toFixed(3)];
  }));
  const oldRows = report.design.arms.map(arm => {
    const { forward, reverse } = totals[arm].primary;
    return [kinds[arm], reference(forward, "old", "exact"), reference(reverse, "old", "exact"), reference(reverse, "old", "top1")];
  });
  const perSeed = report.seeds.flatMap(({ seed, results }) => report.design.arms.slice(1).map(arm => {
    const { forward, reverse } = results[arm].primary;
    return [`${seed} · ${kinds[arm]}`, reference(forward, "new", "exact"), reference(reverse, "new", "exact"), reference(reverse, "new", "top1")];
  }));
  const { updates, supervised_tokens: supervised } = report.seeds[0].training.forward_only;
  return `<p>每组微调训练 ${integer(updates)} 次更新，共 ${integer(supervised)} 个监督 token。每个模板、每个方向一共有 ${totals.base.primary.forward.n} 道题。</p>
    <h3>新事实</h3>
    ${table("reverse-facts-new-results", "新事实的正向生成、反向生成与候选排名", ["版本与问法", "正向生成", "反向生成", "反向排名首位", "平均倒数排名"], newRows)}
    <h3>旧事实的主问法</h3>
    ${table("reverse-facts-old-results", "旧事实在新旧模型中的保留情况", ["版本", "正向生成", "反向生成", "反向排名首位"], oldRows)}
    <details><summary>按种子看新事实的主问法</summary>
      ${table("reverse-facts-seeds", "各 seed 的主问法新事实读出", ["Seed 与微调方向", "正向生成", "反向生成", "反向排名首位"], perSeed)}
    </details>`;
}
