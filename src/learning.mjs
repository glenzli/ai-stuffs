// The contents and chapter links follow the same reading order.
export const learningPath = [
  {
    id: "inputs", title: "从一个反转任务开始", href: "index.html",
    description: "给模型 A B C，想让它答 C B A。先看一个符号怎样进模型，以及哪里写下正确答案。",
    further: [["data-tokenizer.html#tokenizer-title", "Tokenizer 与输入单位"], ["packing-correctness.html", "监督位置与样本隔离"]],
  },
  {
    id: "forward", title: "模型怎样猜下一个符号？", href: "transformer-lab.html",
    description: "沿着答案的第一个位置走，看看模型怎样读取前文，又怎样给每个候选符号打分。",
    further: [["transformer-anatomy.html", "权重与形状"], ["architecture-variants.html", "结构变体"]],
  },
  {
    id: "update", title: "猜错之后，权重怎样变？", href: "training.html",
    description: "知道正确答案后，看看损失怎样从一次猜测算出来，梯度又怎样改变权重。",
    further: [["training-deep.html#tie-title", "词表交叉熵与梯度"], ["backpropagation.html", "整层反向传播核验"]],
  },
  {
    id: "evidence", title: "模型学会了什么？", href: "learning-run.html",
    description: "回到实际训练，把同一道题的前后输出摆在一起，再试试比训练样本更长的题。",
    further: [["generalization-analysis.html", "诊断长度外推失败"], ["grokking.html", "追踪模加法的延迟泛化"], ["text-training-project.html", "训练自然语言小模型"], ["model-evaluation.html#generalization", "训练、验证与泛化"], ["paired-evaluation.html", "配对比较结果"]],
  },
  {
    id: "reproduce", title: "训练停下来以后", href: "model-artifacts.html",
    description: "用存下的模型可以再次生成。要从断点继续训练，还得知道下一批数据和下一次更新从哪里开始。",
    further: [["reproducibility-lab.html", "找到复现的首个差异"], ["training-failures.html", "相同输入的故障回放"], ["numerical-computing.html", "数值稳定与混合精度"], ["optimization-dynamics.html", "优化器与更新尺度"]],
  },
  {
    id: "systems", title: "一张卡放不下时", href: "engineering.html",
    description: "还是一次参数更新。模型和数据变大后，看看哪些工作能分给不同设备，以及哪些结果必须汇合。",
    further: [["training-step-profile.html", "比较完整训练 step"], ["training-systems-deep.html", "并行与数值精度"], ["performance-analysis.html", "测量性能瓶颈"], ["initialization-width.html", "初始化与宽度迁移"], ["batch-noise.html", "Batch 与学习预算"], ["chunked-cross-entropy.html", "输出层保存量与精确梯度"]],
  },
  {
    id: "posttraining", title: "预训练之后，还能改变什么？", href: "posttraining.html",
    description: "换一批示例、换一种评分，模型的回答会发生怎样的变化？",
    further: [["finetuning-recipe.html", "拆解微调配方"], ["rl-posttraining.html", "RL 后训练"], ["distillation-data.html", "教师与蒸馏"]],
  },
  {
    id: "inference", title: "模型怎样把答案写出来？", href: "inference-engine.html",
    description: "看一次实际请求进来后，哪些计算在开头做，哪些要随着每个新 token 继续。",
    further: [["decoding-algorithms.html", "比较解码方法"], ["efficient-inference.html", "量化与投机解码"], ["reasoning-compute.html", "推理计算与预算"]],
  },
];

export const learningBranches = [
  { title: "改变模型的表现", href: "posttraining.html", description: "从微调数据到参数，追踪训练究竟改了什么。", links: [["finetuning-recipe.html", "拆解微调配方"], ["finetuning-attribution.html", "微调数据归因实测"], ["finetuning-linearization.html", "检验微调的一阶近似"], ["reverse-facts.html", "事实的正向与反向读出"], ["model-editing.html", "直接编辑权重"], ["rl-posttraining.html", "RL 后训练"]] },
  { title: "让模型查到资料", href: "retrieval-project.html", description: "从一条中文问题出发，看看分段、召回和重排怎样改变模型读到的证据。", links: [["retrieval-project.html", "真实中文检索实战"], ["lab.html", "检索沙盘"], ["efficient-inference.html", "量化与投机解码"]] },
  { title: "从对话到使用工具", href: "agents-context.html", description: "继续看模型怎样读图、调用工具，以及延长推理会花多少计算。", links: [["reasoning-compute.html", "推理计算"], ["multimodal.html", "多模态"], ["agents-context.html", "工具与上下文"], ["frontier.html", "能力与应用专题"]] },
];

// Optional reports link back to the chapter that gives them context.
export const learningAttachments = {
  "finetuning-linearization": { stage: "evidence", next: "model-editing" },
  "grokking": { stage: "evidence", next: "learning-mechanisms" },
  "reverse-facts": { stage: "evidence", next: "model-editing" },
  "generalization-analysis": { stage: "evidence", next: "text-training-project" },
  "text-training-project": { stage: "evidence", next: "reproducibility-lab" },
  "reproducibility-lab": { stage: "reproduce", next: "training-step-profile" },
  "training-step-profile": { stage: "systems", next: "retrieval-project" },
  "retrieval-project": { stage: "inference" },
};
