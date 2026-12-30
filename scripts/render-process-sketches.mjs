import { archivedBytePieces, hexByte } from "./render-process-demos.mjs";
import { readout, reversalSequence } from "./render-reversal-walkthrough.mjs";

const cells = values => values.map(value => `<span>${value}</span>`).join(" ");
const threeColumns = (name, values) => `<code class="sketch-three-columns" data-runtime-readout="${name}">${cells(values)}</code>`;
const fixed = value => value.toFixed(4);
const percent = probability => `${(100 * probability).toFixed(2)}%`;
const escapeText = text => text.replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;");

function requestPath({ request, config, matrix_preview: matrix, first_generated_ids: generated, stream_fragments: emitted }) {
  const rows = matrix.input_ids.length;
  const path = [
    ["#text-token-boundaries", "原文", `<code lang="zh-CN" data-no-translate>${escapeText(request)}</code>`],
    ["#text-model-matrices", "输入编号", `<code>${matrix.input_ids.join(" · ")}</code>`],
    ["#text-model-matrices", "查表取数", `<code>${rows} × ${config.width}</code>`],
    ["#text-first-score", "首步选最高分", `<code>ID ${generated[0]}</code>`],
    ["#byte-stream-steps", `收到 ID ${generated[1]} 后`, `<code lang="zh-CN" data-no-translate>${escapeText(emitted[1])}</code>`],
  ];
  return `
    <nav class="process-sketch" aria-label="这次请求的路径">
      <ol class="sketch-path" role="list">
        ${path.map(([href, label, value]) => `<li><a href="${href}"><span>${label}</span>${value}</a></li>`).join("")}
      </ol>
    </nav>`;
}

function byteBoundaries(caseData) {
  const encoder = new TextEncoder();
  const pieces = archivedBytePieces(caseData);
  const ids = caseData.matrix_preview.input_ids.slice(1);
  let offset = 0;
  const tokens = ids.map(id => {
    const start = offset;
    const bytes = pieces.get(id);
    offset += bytes.length;
    return { id, start, end: offset, bytes };
  });
  const tokenEnds = tokens.map(token => token.end);
  const characters = [];
  const characterBoundaries = new Set([0]);
  offset = 0;
  for (const character of caseData.request) {
    const bytes = [...encoder.encode(character)];
    const crossed = tokenEnds.some(end => offset < end && end < offset + bytes.length);
    characters.push({ character, bytes, crossed });
    offset += bytes.length;
    characterBoundaries.add(offset);
  }
  const wordRow = characters.map(({ character, bytes, crossed }) =>
    `<span class="sketch-byte-chip" style="--span:${bytes.length}"${crossed ? " data-split-byte" : ""} lang="zh-CN" data-no-translate>${escapeText(character)}</span>`).join("");
  const bytes = characters.flatMap(({ bytes, crossed }) => bytes.map(byte =>
    `<span${crossed ? " data-split-byte" : ""}>${hexByte(byte)}</span>`)).join(" ");
  const tokenRow = tokens.map(({ id, start, end, bytes }, position) => {
    const crossed = !characterBoundaries.has(start) || !characterBoundaries.has(end);
    return `
      <div class="sketch-token-piece" style="--span:${bytes.length}"${crossed ? " data-split-byte" : ""}>
        ${readout(`text-sketch-piece-${position}`, id)}
        ${readout(`text-sketch-piece-bytes-${position}`, bytes.map(hexByte).join(" "))}
      </div>`;
  }).join("");
  return `
    <figure class="process-sketch" id="text-token-boundaries">
      <figcaption>同一排字节，两种边界</figcaption>
      <dl class="sketch-byte-layout" style="--byte-count:${offset}">
        <div><dt>原文中的字</dt><dd><div class="sketch-byte-lane">${wordRow}</div></dd></div>
        <div><dt>UTF-8 字节</dt><dd><code class="sketch-byte-lane" data-runtime-readout="text-sketch-utf8">${bytes}</code></dd></div>
        <div><dt>合并后的 token</dt><dd><div class="sketch-byte-lane">${tokenRow}</div></dd></div>
      </dl>
    </figure>`;
}

function textMatrices({ config, matrix_preview: matrix }) {
  const count = matrix.input_ids.length;
  const positions = matrix.input_ids.map((id, position) => {
    const selected = position === count - 1 ? " data-sketch-selected" : "";
    return {
      input: `<tr${selected}><th scope="row"><code>${position} · ${id}</code></th><td>${threeColumns(`text-sketch-embedding-${position}`, matrix.embedding[position].map(fixed))}</td></tr>`,
      output: `<tr${selected}><th scope="row"><code>${position}</code></th><td>${threeColumns(`text-sketch-scores-${position}`, matrix.scores[position].map(fixed))}</td></tr>`,
    };
  });
  return `
    <figure class="process-sketch" id="text-model-matrices">
      <figcaption>四个位置，两张表</figcaption>
      <div class="sketch-matrices">
        <div>
          <table class="walk-table sketch-matrix">
            <caption><span>查表取出的数</span> ${readout("text-sketch-embedding-shape", `${count} × ${config.width}`)}</caption>
            <thead><tr><th scope="col">位置与 ID</th><th scope="col" aria-label="前 3 列"><span class="sketch-three-columns" aria-hidden="true">${cells([1, 2, 3])}</span></th></tr></thead>
            <tbody>${positions.map(row => row.input).join("")}</tbody>
          </table>
        </div>
        <div>
          <table class="walk-table sketch-matrix sketch-score-matrix">
            <caption><span>给候选打的分</span> ${readout("text-sketch-scores-shape", `${count} × ${config.vocab_size}`)}</caption>
            <thead><tr><th scope="col">位置</th><th scope="col">${threeColumns("text-sketch-score-ids", matrix.score_ids)}</th></tr></thead>
            <tbody>${positions.map(row => row.output).join("")}</tbody>
          </table>
        </div>
      </div>
    </figure>`;
}

function textFeedback({ matrix_preview: matrix, first_generated_ids: generated }) {
  const labels = ["第一次前向", "第二次前向"];
  const rows = labels.map((label, round) => {
    const tail = round === 0 ? "" : ` <span data-sketch-appended>${generated[0]}</span>`;
    return `
      <div>
        <dt>${label}</dt>
        <dd>
          <code data-runtime-readout="text-sketch-prefix-${round}">${matrix.input_ids.join(" ")}${tail}</code>
          <span aria-hidden="true">→</span>
          <span class="sketch-selected-id">ID ${readout(`text-sketch-generated-${round}`, generated[round])}</span>
        </dd>
      </div>`;
  }).join("");
  return `
    <figure class="process-sketch">
      <figcaption>再把选出的编号接回去</figcaption>
      <dl class="sketch-prefix-lane">${rows}</dl>
    </figure>`;
}

function crossEntropy(scores, label) {
  const peak = Math.max(...scores);
  return Math.log(scores.reduce((total, score) => total + Math.exp(score - peak), 0)) + peak - scores[label];
}

function trainingUpdate(caseData) {
  const { names, labels } = reversalSequence(caseData);
  const update = caseData.update;
  const [row, column] = update.coordinate;
  const old = caseData.lookup.embedding_rows[row][column];
  const change = -update.learning_rate * update.gradient;
  const supervised = labels.map((label, position) => ({ label, position }))
    .filter(({ label }) => label !== caseData.ignore_index);
  const before = supervised.map(({ label }, index) => crossEntropy(update.logits_before[index], label));
  const after = supervised.map(({ label }, index) => crossEntropy(update.logits_after[index], label));
  const mean = values => values.reduce((sum, loss) => sum + loss, 0) / values.length;
  const delta = `${change >= 0 ? "+" : ""}${change.toFixed(8)}`;
  const coordinate = readout("update-sketch-coordinate", `E[${row}, ${column}]`);
  const lossRows = supervised.map(({ position, label }, index) => `
              <div><dt><code>${position} · ${names[label]}</code></dt><dd>${readout(`update-sketch-loss-${position}`, fixed(before[index]))}</dd></div>`).join("");
  return `
    <figure class="process-sketch" id="weight-update-sketch">
      <figcaption>同一道反转题，走一次参数更新</figcaption>
      <div class="sketch-update">
        <ol class="sketch-update-path" role="list">
          <li><span>前向打分</span>${readout("update-sketch-shape", `[1, ${labels.length}, ${names.length}]`)}<small>1 道题 × 8 个位置 × 8 个候选</small></li>
          <li><span>取四格的平均损失</span>${readout("update-sketch-loss-before", fixed(mean(before)))}</li>
          <li><span>反传到 A 的第一列</span>${readout("update-sketch-gradient", update.gradient.toFixed(8))}</li>
          <li><span>更新这一格的权重</span>${readout("update-sketch-weight-change", delta)}</li>
        </ol>
        <div class="sketch-update-values">
          <div>
            <p class="sketch-minor-title">更新前，四格各算一次交叉熵</p>
            <dl class="sketch-loss-lane">${lossRows}
            </dl>
          </div>
          <div>
            <p class="sketch-minor-title">从 ${coordinate} 原值减去学习率 × 梯度</p>
            <p class="sketch-update-equation">
              ${readout("update-sketch-weight-before", old.toFixed(8))}
              <span aria-hidden="true">→</span>
              ${readout("update-sketch-weight-after", update.weight_after.toFixed(8))}
            </p>
            <p class="sketch-update-rate">SGD 学习率 ${readout("update-sketch-lr", update.learning_rate.toFixed(2))}</p>
          </div>
        </div>
        <table class="walk-table sketch-update-table">
          <caption>更新后，把同一题再跑一遍</caption>
          <thead><tr><th scope="col">指标</th><th scope="col">更新前</th><th scope="col">更新后</th></tr></thead>
          <tbody>
            <tr><th scope="row">SEP 那格给 C 的概率</th><td>${readout("update-sketch-prob-before", percent(Math.exp(-before[0])))}</td><td>${readout("update-sketch-prob-after", percent(Math.exp(-after[0])))}</td></tr>
            <tr><th scope="row">四格平均交叉熵（nat）</th><td><code>${fixed(mean(before))}</code></td><td>${readout("update-sketch-loss-after", fixed(mean(after)))}</td></tr>
          </tbody>
        </table>
      </div>
    </figure>`;
}

export function renderProcessSketches(cases) {
  return {
    requestPath: requestPath(cases.token),
    byteBoundaries: byteBoundaries(cases.token),
    textMatrices: textMatrices(cases.token),
    textFeedback: textFeedback(cases.token),
    trainingUpdate: trainingUpdate(cases.shift),
  };
}
