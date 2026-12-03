const names = {
  direct: "直接预测",
  state_tokens: "逐状态 token",
  fillers: "填充 token",
  latent: "连续状态展开",
};
const number = value => value.toLocaleString("en-US");
const rate = (hits, total) => total > 0 ? `${(100 * hits / total).toFixed(1)}%（${hits}/${total}）` : "—";

function table(id, title, columns, rows) {
  return `<div id="${id}" class="compare-wrap" tabindex="0" role="region" aria-label="${title}">
    <table class="research-compact-table">
      <thead><tr>${columns.map(column => `<th scope="col">${column}</th>`).join("")}</tr></thead>
      <tbody>${rows.map(([name, ...cells]) =>
        `<tr><th scope="row">${name}</th>${cells.map(cell => `<td>${cell}</td>`).join("")}</tr>`).join("")}</tbody>
    </table>
  </div>`;
}

function datasets(results) {
  return [
    ["训练题抽查", results.train_probe.all_lengths],
    ["训练长度内的未见整串", results.held_compositions.all_lengths],
    ["训练长度内的留出相邻对", results.held_pairs.all_lengths],
    ...Object.entries(results.longer.by_length).map(([length, counts]) => [`长度外 · ${length} 步`, counts]),
  ];
}

function terminalRows(results, arms) {
  return datasets(results).map(([label, counts]) => [
    label, ...arms.map(arm => rate(counts.arms[arm].terminal, counts.n)), rate(counts.copy_start, counts.n),
  ]);
}

export function renderReasoningStateTracking(report) {
  if (report?.schema !== "reasoning-state-tracking-v1" || report.status !== "passed" ||
      report.runtime?.device !== "cpu" || report.seeds?.length !== 3) {
    throw new Error("Missing verified state-tracking experiment report");
  }
  const { aggregate, design, seeds } = report;
  const { arms, training, inference } = design;
  const groups = datasets(aggregate).slice(1);
  const terminalColumns = ["测试条件", ...arms.map(arm => names[arm]), "直接抄起点"];
  const stateRows = groups.map(([label, { n, step_n: steps, arms: results }]) => {
    const state = results.state_tokens;
    return [label, rate(state.teacher_steps, steps), rate(state.free_steps, steps),
      rate(state.local_steps, steps), rate(state.valid_trajectory, n),
      rate(state.trajectory, n), rate(state.terminal_wrong_trace, n)];
  });
  const fillerRows = groups.map(([label, { n, arms: results }]) => {
    const filler = results.fillers;
    return [label, rate(filler.generated_format, n), rate(filler.terminal, n), rate(filler.scheduled_terminal, n)];
  });
  const editRows = groups.map(([label, { intervention: edit }]) => [
    label, number(edit.eligible), rate(edit.follows_terminal, edit.eligible), rate(edit.follows_suffix, edit.eligible),
    rate(edit.original_terminal, edit.eligible),
  ]);
  const trainRows = arms.map(arm => [
    names[arm], number(training.arms[arm].supervised_positions), number(training.arms[arm].decoder_positions),
  ]);
  const lengths = [design.train_lengths.at(-1), Number(Object.keys(inference).at(-1))];
  const budgetRows = lengths.flatMap(length => arms.map(arm => {
    const budget = inference[length][arm];
    return [`${length} 步 · ${names[arm]}`, budget.visible_tokens, budget.serial_slots, number(budget.causal_pairs_per_block)];
  }));

  return `<p>每组 ${number(design.model_parameters)} 个参数。从头训练 ${seeds.length} 个种子，每个种子内四组的初始权重、训练样本和批次顺序配对。用 ${number(training.distinct_examples)} 道训练题轮转 ${training.epochs} 轮，累计 ${number(training.updates)} 次更新。训练长度为 ${design.train_lengths[0]}–${design.train_lengths.at(-1)} 步。</p>
    <p>同长度的未见整串按完整操作序列留出，训练仍可包含其中的短片段。另一组题含训练任何位置都未出现的相邻有序对，组成这些对的单项操作已见过。长度外组沿用训练的相邻对支持。每个操作串配上所有可能起点，均匀猜测末态的正确率为 ${(100 / design.state_count).toFixed(0)}%。</p>
    <h3>自由生成的末态正确率</h3>
    ${table("reasoning-tracking-terminal", "状态追踪末态准确率", terminalColumns, terminalRows(aggregate, arms))}
    <p class="source-note">每题取最高分 token。合计分母包括同一道题在各个种子的预测。训练题抽查用一份固定子集衡量拟合。</p>
    <details>
      <summary>逐种子的末态结果</summary>
      ${seeds.map(({ seed, results }) =>
        `<h4>Seed ${seed}</h4>${table(`reasoning-tracking-seed-${seed}`, `Seed ${seed} 的末态准确率`,
          terminalColumns, terminalRows(results, arms))}`).join("")}
    </details>
    <details>
      <summary>自由轨迹、给定前缀与填充格式</summary>
      ${table("reasoning-tracking-states", "逐状态组的轨迹与步骤正确率",
        ["测试条件", "给定真前缀逐步正确", "自由逐步正确", "相邻状态符合操作", "轨迹均为合法状态", "整条轨迹正确", "末态正确且轨迹有误"],
        stateRows)}
      <p class="source-note">给定真前缀时，每步读到真实的前序状态。自由生成把自己输出的 token 接回。前三个指标按全部步骤计数，其余按题计数。相邻状态一致使用预测的前一状态，即使它已偏离真实轨迹。</p>
      ${table("reasoning-tracking-fillers", "填充组的格式与末态准确率",
        ["测试条件", "自由生成符合格式", "自由生成末态", "给定填充前缀的末态"], fillerRows)}
      <p class="source-note">格式正确要求末态之前全为填充符号，最后一个 token 属于合法状态。额外用固定填充前缀重算末态，检查格式错误能解释多少答案误差。</p>
    </details>
    <h3>改一个正确的中间状态，答案会跟着改吗？</h3>
    <p>挑出自由生成整条轨迹都正确的题。在中点把一个输出换成另一个合法状态，保留原题、此前输出与后续操作，再从改写处继续贪心生成。对替换状态执行剩余置换得到反事实后缀。置换保持一一对应，反事实末态与原末态必定不同。</p>
    ${table("reasoning-tracking-intervention", "单状态替换对续算的影响",
      ["测试条件", "基线轨迹全对的题数", "命中反事实末态", "整条反事实后缀正确", "仍命中原末态"], editRows)}
    <details>
      <summary>训练与解码的计算账本</summary>
      ${table("reasoning-tracking-training-budget", "各组训练的监督位置与计算位置",
        ["模型", "每种子的监督位置", "每种子的解码计算位置"], trainRows)}
      ${table("reasoning-tracking-inference-budget", "两个代表长度的推理预算",
        ["长度与模型", "输出 token 数", "串行解码槽数", "每层可见的 query–key 对"], budgetRows)}
      <p class="source-note">计数以单题的缓存解码为准，包含处理输入时的可见 query–key 对。连续展开只输出末态 token，内部仍串行运行共享块。训练中逐状态组与填充组可并行计算给定前缀的各个位置。这里按位置和可见注意力对计账，实际 FLOPs 和延迟还取决于算子实现。</p>
    </details>`;
}
