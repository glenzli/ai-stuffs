import { $, $$ } from "../core.js";

const relocatedReplayFragments = new Set([
  "#first-text-tokens",
  "#text-token-boundaries",
  "#text-model-matrices",
  "#text-first-score",
  "#byte-stream-steps",
]);

export function initHome() {
  const replayLink = $("[data-moved-text-replay]");
  const openRelocatedReplay = () => {
    const { hash, search } = window.location;
    if (!replayLink || !relocatedReplayFragments.has(hash)) return false;
    const target = new URL(replayLink.href);
    target.search = search;
    target.hash = hash;
    window.location.replace(target.href);
    return true;
  };
  if (openRelocatedReplay()) return;
  window.addEventListener("hashchange", openRelocatedReplay);

  const lookup = $("[data-lookup-board]");
  if (lookup) {
    const choices = $$("[data-lookup-index]", lookup);
    const tableRows = $$("[data-lookup-table-row]", lookup);
    const inputRows = $$("[data-lookup-input-row]", lookup);
    const path = $("[data-lookup-path]", lookup);
    for (const choice of choices) {
      choice.addEventListener("click", () => {
        const id = choice.dataset.lookupId;
        const position = choice.dataset.lookupIndex;
        for (const button of choices) button.setAttribute("aria-pressed", String(button === choice));
        for (const row of tableRows) row.toggleAttribute("data-lookup-selected", row.dataset.lookupTableRow === id);
        for (const row of inputRows) row.toggleAttribute("data-lookup-selected", row.dataset.lookupInputRow === position);
        path.textContent = `E[${id}] → X[${position}]`;
      });
    }
  }

  const scaleData = {
    token: {
      kicker: "静态查表表示",
      title: "同一词，查到同一行",
      body: "Word2Vec、GloVe 和 LLM 的输入 embedding 表都是这样：词表是 V 行，每行是 d 维参数，查表等价于 one-hot 乘矩阵。区别在于 LLM 之后还会经过上下文层，形成随输入语境变化的隐藏状态。",
      shape: "1 × d",
      data: "1 × 768",
      context: "不随句境改变",
      reduce: "还不足以表示整句",
    },
    context: {
      kicker: "上下文状态",
      title: "同一词，在不同句里各有坐标",
      body: "经过注意力层后，每个位置都有一个随上下文变化的状态。BERT 的“苹果”在“吃苹果”和“苹果发布会”里会不同；但它仍然是每个 token 一个向量。",
      shape: "T × d",
      data: "T × 768",
      context: "随整句上下文改变",
      reduce: "需要 pooled / mean / 专用 head",
    },
    sentence: {
      kicker: "句子级表示",
      title: "把整段意思压成一个检索单位",
      body: "句向量模型需要一个聚合规则，例如 CLS、mean pooling，或在对比训练中学习如何读这些 token 状态。聚合后保留哪些信息，取决于表示维度、聚合规则和训练目标。",
      shape: "1 × d",
      data: "1 × 1024",
      context: "代表整段输入",
      reduce: "池化 + 归一化 + 投影",
    },
  };
  
  const scaleButtons = $$("[data-scale]");
  if (scaleButtons.length) {
    const fields = {
      kicker: $("[data-scale-kicker]"),
      title: $("[data-scale-title]"),
      body: $("[data-scale-body]"),
      shape: $("[data-scale-shape]"),
      data: $("[data-scale-data]"),
      context: $("[data-scale-context]"),
      reduce: $("[data-scale-reduce]"),
    };
    scaleButtons.forEach((button) => {
      button.addEventListener("click", () => {
        const data = scaleData[button.dataset.scale];
        scaleButtons.forEach((item) => {
          item.setAttribute("aria-selected", String(item === button));
        });
        fields.kicker.textContent = data.kicker;
        fields.title.textContent = data.title;
        fields.body.textContent = data.body;
        fields.shape.textContent = data.shape;
        fields.data.textContent = data.data;
        fields.context.textContent = data.context;
        fields.reduce.textContent = data.reduce;
      });
    });
  }
}
