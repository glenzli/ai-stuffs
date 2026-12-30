export const readout = (name, value) => `<code data-runtime-readout="${name}">${value}</code>`;

export function reversalSequence(caseData) {
  const { symbols, problem } = caseData;
  const names = Object.keys(symbols).sort((left, right) => symbols[left] - symbols[right]);
  const prefix = ["BOS", ...problem, "SEP"].map(name => symbols[name]);
  const targets = [...problem].reverse().map(name => symbols[name]);
  const input = [...prefix, ...targets];
  const labels = [...prefix.slice(0, -1).map(() => caseData.ignore_index), ...targets, symbols.EOS];
  return { names, prefix, targets, input, labels };
}

export function renderReversalWalkthrough(caseData) {
  const { symbols, lookup } = caseData;
  const { names, prefix, targets, input, labels } = reversalSequence(caseData);
  const columns = caseData.embedding_illustration_width;
  const width = lookup.config.width;
  const rows = lookup.embedding_rows;
  const sep = rows[symbols.SEP].slice(0, columns);
  const sepPositioned = sep.map((value, index) => value + lookup.position_row[index]);
  const firstAnswer = prefix.length - 1;
  const logits = lookup.first_logits;
  const peak = Math.max(...logits);
  const top = logits.indexOf(peak);
  const weights = logits.map(score => Math.exp(score - peak));
  const total = weights.reduce((sum, weight) => sum + weight, 0);
  const probability = id => `${(100 * weights[id] / total).toFixed(2)}%`;
  const token = id => `<code>${names[id]} · ${id}</code>`;
  const vector = (name, values) => `<code class="walk-vector" data-runtime-readout="${name}">${values.slice(0, columns)
    .map(value => `<span>${value.toFixed(4)}</span>`).join(" ")}</code>`;

  return {
    prefix: readout("lookup-prefix", prefix.join(", ")),
    tableShape: readout("lookup-table-shape", `${rows.length} × ${width}`),
    inputShape: readout("lookup-input-shape", `${prefix.length} × ${width}`),
    previewShape: readout("embedding-shape-demo", `${rows.length} × ${columns}`),
    choices: prefix.map((id, position) => `
      <button type="button" data-lookup-index="${position}" data-lookup-id="${id}" aria-pressed="${position === firstAnswer}">
        <strong>${names[id]}</strong><code>ID ${id}</code>
      </button>`).join("\n"),
    lookupRows: rows.map((row, id) => {
      const used = prefix.includes(id) ? " data-lookup-used" : "";
      const selected = id === symbols.SEP ? " data-lookup-selected" : "";
      return `
        <tr data-lookup-table-row="${id}"${used}${selected}>
          <th scope="row">${token(id)}</th>
          <td>${vector(`lookup-table-row-${id}`, row)}</td>
        </tr>`;
    }).join("\n"),
    inputRows: prefix.map((id, position) => `
      <tr data-lookup-input-row="${position}"${position === firstAnswer ? " data-lookup-selected" : ""}>
        <th scope="row"><code>${position} · ${names[id]}</code></th>
        <td>${vector(`lookup-input-row-${position}`, rows[id])}</td>
      </tr>`).join("\n"),
    selectedLookup: `E[${symbols.SEP}] → X[${firstAnswer}]`,
    homeSepInput: vector("home-sep-input", sep),
    homeSepPositioned: vector("home-sep-positioned", sepPositioned),
    homeSepContext: vector("home-sep-context", lookup.block_rows.at(-1)),
    homeScoreRows: [
      { id: top, marker: "模型选中", key: "home-guess-logit", highlight: ' class="walk-focus"' },
      { id: targets[0], marker: "正确开头", key: "home-target-logit", highlight: "" },
    ].map(({ id, marker, key, highlight }) => `
      <tr${highlight}>
        <th scope="row">${token(id)} <small>${marker}</small></th>
        <td>${readout(key, logits[id].toFixed(4))}</td>
      </tr>`).join("\n"),
    homeGuessToken: readout("home-guess-token", names[top]),
    sepEmbedding: vector("lookup-sep-embedding", sep),
    sepPosition: vector("lookup-sep-position", lookup.position_row),
    sepStart: vector("lookup-sep-start", sepPositioned),
    sepBlock1: vector("lookup-sep-block-1", lookup.block_rows[0]),
    sepBlock2: vector("lookup-sep-block-2", lookup.block_rows[1]),
    scoreRows: logits.map((score, id) => {
      const marker = id === targets[0] ? '<small>正确项</small>' : id === top ? '<small>最高分</small>' : "";
      const rowClass = id === targets[0] ? ' class="walk-focus"' : id === top ? ' class="walk-prediction"' : "";
      return `
        <tr${rowClass}>
          <th scope="row">${token(id)} ${marker}</th>
          <td>${readout(`lookup-logit-${id}`, score.toFixed(4))}</td>
          <td>${readout(`lookup-probability-${id}`, probability(id))}</td>
        </tr>`;
    }).join("\n"),
    topId: readout("lookup-top-id", top),
    targetRows: input.map((id, position) => {
      const label = labels[position];
      const target = label === caseData.ignore_index ? `<code>${label}</code>` : token(label);
      return `
        <tr${position === firstAnswer ? ' class="walk-focus"' : ""}>
          <th scope="row"><code>${position}</code></th>
          <td>${token(id)}</td>
          <td>${target}</td>
        </tr>`;
    }).join("\n"),
    firstProbability: `<code>${probability(targets[0])}</code>`,
    firstLoss: readout("lookup-first-loss", (Math.log(total) + peak - logits[targets[0]]).toFixed(4)),
  };
}
