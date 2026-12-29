import { $, $$ } from "../core.js";

export function initHome() {
  const pipelineSteps = [
    {
      kicker: "原始材料",
      title: "先标出题目的边界",
      body: "反转题已经约定 A、B、C 各是一个符号。任务在开头加 BOS，在题末加 SEP，给下一步准备五个位置。",
      input: "A B C",
      action: "加上边界标记",
      next: "token 片段",
    },
    {
      kicker: "离散索引",
      title: "每个片段查一个编号",
      body: "片段划好后逐个查词表。BOS 查到 1，A 查到 4，五个片段依次得到 1、4、5、6、2，占五个输入位置。把 B 条各有 T 个位置的输入排成一批，形状就是 [B, T]。",
      input: "token 列表",
      action: "查词表映射",
      next: "形状 [B, T]",
    },
    {
      kicker: "查表与上下文",
      title: "每个 ID 取出一行可训练参数",
      body: "E[4] 从输入表里取出 A 对应的一行。每行 d 个数，B 条各 T 个位置就得到 [B, T, d]。进了上下文层以后，位置和前文会改变每一格的表示。",
      input: "整数 ID",
      action: "gather + context",
      next: "浮点张量",
    },
    {
      kicker: "形成预测",
      title: "每个位置都能预测下一格",
      body: "语言模型把当前位置的隐藏状态投到词表，为每个候选编号给出一个 logit。生成时用最后一格挑出新编号，训练时则把有目标的那几格分别拿来计损失。",
      input: "隐藏状态 h",
      action: "线性投影",
      next: "词表分数",
    },
    {
      kicker: "负反馈",
      title: "看模型给标准答案多少概率",
      body: "SEP 这一格的正确答案是 C。模型给 C 的概率越小，这一格的交叉熵越大。训练把需要计分的各格损失取平均。",
      input: "预测 + 目标",
      action: "cross entropy",
      next: "标量 loss",
    },
    {
      kicker: "参数更新",
      title: "自动微分沿原路返回梯度",
      body: "反向传播沿计算图求各可训练参数的梯度，优化器据此更新。lookup 分支只访问部分 E 行；完整词表输出通常有稠密梯度，权重绑定后也会加回 E。",
      input: "loss + 计算图",
      action: "autograd + optimizer",
      next: "新的参数",
    },
  ];
  
  const pipelineButtons = $$("[data-pipeline-step]");
  if (pipelineButtons.length) {
    const fields = {
      index: $("[data-pipeline-index]"),
      kicker: $("[data-pipeline-kicker]"),
      title: $("[data-pipeline-title]"),
      body: $("[data-pipeline-body]"),
      input: $("[data-pipeline-input]"),
      action: $("[data-pipeline-action]"),
      next: $("[data-pipeline-next]"),
    };
    pipelineButtons.forEach((button) => {
      button.addEventListener("click", () => {
        const step = Number(button.dataset.pipelineStep);
        const data = pipelineSteps[step];
        pipelineButtons.forEach((item) => {
          item.setAttribute("aria-selected", String(item === button));
        });
        fields.index.textContent = String(step + 1).padStart(2, "0");
        fields.kicker.textContent = data.kicker;
        fields.title.textContent = data.title;
        fields.body.textContent = data.body;
        fields.input.textContent = data.input;
        fields.action.textContent = data.action;
        fields.next.textContent = data.next;
      });
    });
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
