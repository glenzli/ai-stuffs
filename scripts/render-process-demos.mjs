import { readout, reversalSequence } from "./render-reversal-walkthrough.mjs";

const escapeText = text => text.replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;");
const fixed = number => number.toFixed(4);
const percent = number => `${(100 * number).toFixed(2)}%`;

function renderPlayer({ id, title, steps, diagram = "" }) {
  return `
    <figure class="process-demo" id="${id}" data-process-demo data-process-state="0" aria-labelledby="${id}-title">
      <figcaption class="process-heading">
        <span id="${id}-title">${title}</span>
        <div class="process-actions" data-process-controls hidden>
          <button type="button" data-process-prev aria-label="上一步" title="上一步">‹</button>
          <button type="button" data-process-play aria-pressed="false">
            <span data-play-label>播放</span><span data-pause-label hidden>暂停</span>
          </button>
          <button type="button" data-process-next aria-label="下一步" title="下一步">›</button>
        </div>
      </figcaption>
      <div class="process-steps" role="group" aria-label="演示步骤" data-process-controls hidden>
        ${steps.map(({ label }, i) => `<button type="button" data-process-step="${i}" aria-pressed="${i === 0}">${label}</button>`).join("")}
      </div>
      <output class="process-status" aria-live="polite" data-process-status></output>
      <div class="process-stage">${diagram}
        ${steps.map(({ body }, i) => `<div class="process-frame" data-process-frame="${i}"${i === 0 ? "" : " hidden"}>${body}</div>`).join("")}
      </div>
    </figure>`;
}

function attentionWeights(row, query) {
  const peak = Math.max(...row.slice(0, query + 1));
  const weights = row.map((score, position) => position <= query ? Math.exp(score - peak) : 0);
  const total = weights.reduce((sum, weight) => sum + weight, 0);
  return weights.map(weight => weight / total);
}

function renderAttention(caseData, { names, prefix }) {
  const { queries, scores, value_first: values } = caseData.lookup.attention;
  const notes = [
    "A 在位置 1。它只给 BOS 和自己分配权重，后面三格的权重都是零。",
    "换到 SEP。它在位置 4，能读到全部五格。对这一排分数做 softmax，得到的五份权重加起来是 1。",
  ];
  const steps = queries.map((query, rowIndex) => {
    const row = scores[rowIndex];
    const weights = attentionWeights(row, query);
    const cells = prefix.map((id, position) => {
      const blocked = position > query;
      const mark = `attention-${query}`;
      return `
        <tr${blocked ? " data-attention-masked" : ""}${position === query ? " data-attention-query" : ""}>
          <th scope="row"><code>${position} · ${names[id]}</code></th>
          <td>${readout(`${mark}-score-${position}`, blocked ? "—" : fixed(row[position]))}</td>
          <td class="process-weight">
            <span class="process-weight-track" aria-hidden="true"><span style="--weight:${percent(weights[position])}"></span></span>
            ${readout(`${mark}-weight-${position}`, percent(weights[position]))}
          </td>
        </tr>`;
    }).join("");
    return {
      label: rowIndex === 0 ? "从 A 看" : "换到 SEP",
      body: `
        <p class="process-note">${notes[rowIndex]}</p>
        <table class="process-table">
          <thead><tr><th scope="col">读取位置</th><th scope="col">缩放后的分数</th><th scope="col">注意力权重</th></tr></thead>
          <tbody>${cells}</tbody>
        </table>`,
    };
  });
  const weights = attentionWeights(scores.at(-1), queries.at(-1));
  const terms = values.map((value, index) => value * weights[index]);
  const output = terms.reduce((sum, term) => sum + term, 0);
  const contributions = prefix.map((id, position) => `
    <tr>
      <th scope="row"><code>${position} · ${names[id]}</code></th>
      <td><code>${percent(weights[position])}</code></td>
      <td>${readout(`attention-value-${position}`, fixed(values[position]))}</td>
      <td>${readout(`attention-term-${position}`, fixed(terms[position]))}</td>
    </tr>`).join("");
  steps.push({
    label: "按权重相加",
    body: `
      <p class="process-note">只算第一列。把每格的值乘上刚才的权重，再把五个乘积相加。乘积显示到小数点后四位，最后一行用未舍入的数求和。</p>
      <table class="process-table">
        <thead><tr><th scope="col">读取位置</th><th scope="col">权重</th><th scope="col">值向量第一列</th><th scope="col">乘权重后</th></tr></thead>
        <tbody>${contributions}</tbody>
        <tfoot><tr><th scope="row" colspan="3">这个头输出的第一列</th><td>${readout("attention-first-output", fixed(output))}</td></tr></tfoot>
      </table>`,
  });
  return renderPlayer({ id: "attention-steps", title: "跟着一个注意力头", steps });
}

function renderLabels(caseData, { names, prefix, input, labels }) {
  const sequence = [...input, caseData.symbols.EOS];
  const firstAnswer = prefix.length - 1;
  const source = sequence.map((id, index) => `
    <li${index === firstAnswer ? " data-shift-focus" : ""}${index === input.length ? " data-shift-tail" : ""}>
      ${readout(`shift-source-${index}`, names[id])}${index === input.length ? '<span aria-hidden="true">—</span>' : ""}
    </li>`).join("");
  const targets = sequence.slice(1).map((id, index) => {
    const masked = labels[index] === caseData.ignore_index;
    const ignored = masked ? `\n        ${readout(`shift-ignored-${index}`, labels[index])}` : "";
    return `
      <li${index === firstAnswer ? " data-shift-focus" : ""}${masked ? " data-shift-context" : ""}>
        ${readout(`shift-target-${index}`, names[id])}${ignored}
      </li>`;
  }).join("");
  const diagram = `
    <div class="process-shift" style="--process-slots:${sequence.length}">
      <p class="process-lane-label"><span data-shift-initial>完整序列</span><span data-shift-later>模型输入</span></p>
      <ol class="process-token-lane">${source}</ol>
      <p class="process-lane-label">标签行</p>
      <ol class="process-token-lane process-label-lane">${targets}</ol>
    </div>`;
  const steps = [
    { label: "抄下后一格", body: '<p class="process-note">上排是题目和答案拼成的完整序列。下排从第二格开始抄，抄到 EOS。</p>' },
    { label: "往左移一格", body: '<p class="process-note">下排往左移一格。现在 SEP 正下方是 C，它就是读到 SEP 时要预测的符号。EOS 留给最后一个 A 当标签。</p>' },
    { label: "只算答案", body: '<p class="process-note">把只用来读题的前四个标签换成 −100。计算损失时跳过这四格，保留从 SEP 预测 C 到从 A 预测 EOS 的四格。</p>' },
  ];
  return renderPlayer({ id: "label-shift-steps", title: "标签是怎样挪过去的？", diagram, steps });
}

export function archivedBytePieces(caseData) {
  const pieces = new Map(Array.from({ length: 256 }, (_, byte) => [caseData.byte_id_offset + byte, [byte]]));
  for (const [left, right, id] of caseData.ordered_merges) pieces.set(id, [...pieces.get(left), ...pieces.get(right)]);
  return pieces;
}

export const hexByte = byte => byte.toString(16).padStart(2, "0").toUpperCase();

function renderBytes(caseData) {
  const pieces = archivedBytePieces(caseData);
  const decoder = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true });
  const encoder = new TextEncoder();
  let buffered = [];
  let visible = "";
  const notes = [
    "第一个 token 已收到。两个字节只能写出「目」的开头，先留在解码器里。",
    "AE 补齐了「目」的第三个字节。现在能发出一个字，缓冲也清空了。",
    "这次的三个字节直接拼出「标」。把它接到已经显示的「目」后面。",
  ];
  const steps = caseData.first_generated_ids.map((id, index) => {
    const chunk = pieces.get(id);
    const staged = [...buffered, ...chunk];
    const fragment = decoder.decode(Uint8Array.from(chunk), { stream: true });
    const newBytes = chunk.map(byte => `<span class="process-new-byte">${hexByte(byte)}</span>`);
    const priorBytes = buffered.map(byte => `<span>${hexByte(byte)}</span>`);
    buffered = staged.slice(encoder.encode(fragment).length);
    const mark = `byte-step-${index + 1}`;
    const screen = fragment ? `${escapeText(visible)}<span class="process-new-character">${escapeText(fragment)}</span>` : escapeText(visible) || "—";
    visible += fragment;
    return {
      label: `Token ${id}`,
      body: `
        <div class="process-byte-flow">
          <div>
            <p class="process-lane-label">收到的 token</p>
            <div class="process-byte-token">${readout(`${mark}-id`, id)} <span aria-hidden="true">→</span> ${readout(`${mark}-chunk`, chunk.map(hexByte).join(" "))}</div>
          </div>
          <div>
            <p class="process-lane-label">交给 UTF-8 解码</p>
            <code class="process-byte-cells" data-runtime-readout="${mark}-staged">${[...priorBytes, ...newBytes].join(" ")}</code>
            <p class="process-byte-pending">仍暂存 ${readout(`${mark}-pending`, buffered.map(hexByte).join(" ") || "—")}</p>
          </div>
          <div>
            <p class="process-lane-label">屏幕上</p>
            <code class="process-byte-visible" lang="zh-CN" data-no-translate data-runtime-readout="${mark}-visible">${screen}</code>
          </div>
        </div>
        <p class="process-note">${notes[index]}</p>`,
    };
  });
  if (decoder.decode()) throw new Error("The saved generation should end this demo with a complete character");
  return renderPlayer({ id: "byte-stream-steps", title: "第一个字什么时候能发出？", steps });
}

export function renderProcessDemos(cases) {
  const reversal = reversalSequence(cases.shift);
  return {
    attention: renderAttention(cases.shift, reversal),
    labels: renderLabels(cases.shift, reversal),
    bytes: renderBytes(cases.token),
  };
}
