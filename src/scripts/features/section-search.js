export const sectionSearchEntries = [
  {
    href: "reproducibility-lab.html#offline-checks",
    title: "一条命令验收",
    aliases: ["离线复算", "离线验收", "复算索引", "复现实验索引", "check:offline", "offline checks", "offline replay", "evidence index"],
  },
  {
    href: "inference-engine.html#serving-replay",
    title: "同一个模型，答案从哪一步变了？",
    aliases: ["上线回放", "首 token 回放", "serving replay", "prompt template replay"],
  },
  {
    href: "inference-engine.html#first-text-tokens",
    title: "从「模型训练」到屏幕上的第一个字",
    aliases: ["token 是什么", "分词到生成", "text to tokens", "UTF-8 streaming", "first visible character"],
  },
  {
    href: "data-tokenizer.html#text-byte-merges",
    title: "一个「型」字为什么会跨两个 token？",
    aliases: ["字节 BPE", "byte-level BPE", "UTF-8 BPE", "token boundary"],
  },
  {
    href: "training-systems-deep.html#panpipe-slot",
    title: "每块一样重，流水线为什么还会慢？",
    aliases: ["PanPipe", "1F1B slot", "sequence pipeline parallelism", "长序列流水线"],
  },
  {
    href: "rl-posttraining.html#async-rl-queues",
    title: "队列是空的，样本为什么还是旧的？",
    aliases: ["Asynchronous RL Done Right", "rollout staleness queue", "异步 RL 队列", "Little's law"],
  },
  {
    href: "agents-context.html#context-bookmarking",
    title: "还能找回当时看到的读数吗？",
    aliases: ["Context Bookmarking", "recoverable context compression", "上下文书签", "可恢复压缩"],
  },
  {
    href: "generation-mechanisms.html#basil-two-loops",
    title: "Basil 的两种循环各在算什么？",
    aliases: ["Basil 1B", "looped block diffusion", "分块扩散循环"],
  },
  {
    href: "inference-engine.html#mflashkv-lookahead",
    title: "SSD 上的 KV，能提前多久取？",
    aliases: ["MFlashKV", "MiniMax M4 MSA2", "KV lookahead", "SSD KV cache", "SSD KV 预取"],
  },
  {
    href: "architecture-variants.html#native-sparse-deltanet",
    title: "循环状态能扩大，只更新几页吗？",
    aliases: ["Native Sparse DeltaNet", "NSD", "paged recurrent state", "稀疏循环状态"],
  },
  {
    href: "reasoning-compute.html#reversal-blocking",
    title: "算出了中间值，下一步真能用到吗？",
    aliases: ["Reversal Blocking", "Core Coda", "internal writeback", "varloop"],
  },
  {
    href: "model-case-studies.html#qwen4-ngram-embedding",
    title: "Qwen4 的大表，每次读多少？",
    aliases: ["Qwen4 PLE", "Qwen4-35B-A3B", "Qwen4 n-gram", "Qwen4 查表"],
  },
  {
    href: "multimodal.html#molmo3-grounding-heads",
    title: "模型怎样指出图里的杯子？",
    aliases: ["Molmo 3", "Molmo3", "attention-based pointing", "visual grounding", "视觉定位"],
  },
  {
    href: "scaling-laws.html#thoughtful-pretraining",
    title: "同一批文本，还能多学一点吗？",
    aliases: ["TRIP", "Thoughtful Prediction", "笔记奖励", "语料效率"],
  },
  {
    href: "generation-mechanisms.html#flung-text-flow",
    title: "词表概率怎样变成一步流动？",
    aliases: ["FLUNG", "variational flow matching", "VFM", "文本流模型"],
  },
  {
    href: "architecture-variants.html#olmo-causal-routing",
    title: "文档开头，谁来选专家？",
    aliases: ["Olmo causal routing", "Olmo 因果路由", "Olmo EMO", "专家池"],
  },
  {
    href: "attention-kernels.html#lod-attention",
    title: "没展开的 KV，还占多少权重？",
    aliases: ["LoD Attention", "Level of Detail Attention", "KV 区域摘要"],
  },
  {
    href: "model-evaluation.html#reader-outcome-rewards",
    title: "读完这段预测，你能答对什么？",
    aliases: ["Reader Outcome Rewards", "ROR", "Decision Assistants", "读者结果奖励"],
  },
  {
    href: "data-tokenizer.html#streaming-resume",
    title: "流式训练断点，哪些样本还没更新过？",
    aliases: ["流式训练断点", "流式数据恢复", "数据流续训", "预取 游标", "streaming resume", "shuffle buffer resume"],
  },
  {
    href: "training-failures.html#loss-mixture-shift",
    title: "换了训练数据，loss 升高该怎么解释？",
    aliases: ["loss 配比", "loss配比", "来源配比", "损失 配比", "loss mixture", "mixture shift"],
  },
  {
    href: "architecture-variants.html#qsa-indexer",
    title: "QSA 的块索引怎样训练，漏选又怎样测？",
    aliases: ["QSA", "QSA 块索引", "块索引 覆盖", "block indexer"],
  },
  {
    href: "architecture-variants.html#looped-transformer",
    title: "Looped Transformer 怎样增加推理深度？",
    aliases: ["Loop", "LoopLM", "recurrent depth", "深度循环", "循环 Transformer", "GLM-5.4", "Dory 2.0", "Dory2.0"],
  },
  {
    href: "architecture-variants.html#moe-routing-capacity",
    title: "全局负载均衡时，MoE 为什么还会丢 token？",
    aliases: ["MoE 专家容量", "MoE专家容量", "专家容量", "路由组 容量", "expert capacity", "MoE routing capacity"],
  },
  {
    href: "posttraining.html#deletion-tuning",
    title: "权重数值固定，只学习删哪些",
    aliases: ["Deletion Tuning", "置零数对照", "权重置零"],
  },
  {
    href: "posttraining-deep.html#dpo-likelihood",
    title: "DPO 的 margin 上升时，chosen 概率为何还能下降？",
    aliases: ["DPO 似然位移", "DPO 概率下降", "DPO margin", "likelihood displacement"],
  },
  {
    href: "distillation-data.html#distillation-tail",
    title: "教师只给 Top-k 时，蒸馏保留了什么？",
    aliases: ["蒸馏 尾部", "蒸馏尾部概率", "Top-k 蒸馏", "top k distillation", "distillation tail"],
  },
  {
    href: "distillation-data.html#encore-rollout-reuse",
    title: "Encore 怎样复用一批学生轨迹？",
    aliases: ["Encore", "rollout reuse", "轨迹复用", "采样锚定", "anchored rollout reuse"],
  },
  {
    href: "model-evaluation.html#agent-posttraining-evidence",
    title: "怎样验证 Agent 真的改进了一个模型？",
    aliases: ["PostTrainBench-Pro", "agent post-training", "递归自我改进", "自主后训练", "DeepSeek 1214"],
  },
  {
    href: "model-evaluation.html#reward-overoptimization",
    title: "选最高分的回答，任务完成率怎样变化？",
    aliases: ["代理奖励", "奖励过度优化", "reward overoptimization", "best-of-n"],
  },
  {
    href: "model-evaluation.html#split-overlap",
    title: "近重复候选齐不齐，分组能否守住切分？",
    aliases: ["近重复检查", "训练评测重叠", "评测泄漏", "near duplicate", "split overlap", "dataset contamination"],
  },
  {
    href: "model-evaluation.html#zero-failure-bound",
    title: "评测零失败，能排除多大的失败率？",
    aliases: ["零失败", "失败率上界", "zero failure", "binomial upper bound"],
  },
  {
    href: "paired-evaluation.html#pe-budget-allocation",
    title: "评估预算该花在更多题目，还是同题多次生成？",
    aliases: ["评估预算", "同题重复预算", "评估 重复采样", "evaluation budget", "repeat allocation"],
  },
  {
    href: "model-evaluation.html#pass-at-k-protocol",
    title: "Pass@1 一样，Pass@k 为什么能差很多？",
    aliases: ["Pass@k", "Pass@1", "pass at k", "采样协议 题间聚合"],
  },
  {
    href: "uncertainty-calibration.html#conformal-coverage",
    title: "预测集合达到 90% 覆盖，少数任务也有 90% 吗？",
    aliases: ["共形预测", "保形预测", "稀有组覆盖", "split conformal", "conformal prediction"],
  },
  {
    href: "training-systems-deep.html#elastic-checkpoint-resume",
    title: "从两个 rank 恢复到一个，下一步还一样吗？",
    aliases: ["弹性续训", "rank 数变化", "分布式 checkpoint 恢复", "elastic resume", "checkpoint resharding"],
  },
  {
    href: "activation-checkpointing.html#checkpoint-placement",
    title: "检查点分段，怎样利用反向释放的空间？",
    aliases: ["检查点 位置", "激活检查点 位置", "检查点分段", "checkpoint placement", "activation checkpoint placement"],
  },
  {
    href: "scaling-laws.html#lifetime-flops",
    title: "推理多少 token 后，小模型多训练才省 FLOPs？",
    aliases: ["生命周期 FLOPs", "生命周期算力", "推理预算 小模型", "lifetime flops", "inference compute crossover"],
  },
  {
    href: "scaling-laws.html#data-reuse-scaling",
    title: "训练数据用完后，再跑一遍还有多少收益？",
    aliases: ["重复训练 边际", "重复训练边际收益", "数据复用", "data reuse", "data repetition", "multi-epoch scaling"],
  },
  {
    href: "performance-analysis.html#serving-load",
    title: "压测客户端在等待时，排队时延去了哪里？",
    aliases: ["开环压测", "闭环压测", "压测 排队", "open-loop load", "closed-loop load", "coordinated omission"],
  },
  {
    href: "inference-engine.html#prefill-stalls",
    title: "平均出字速度一样，为什么还是会卡一下？",
    aliases: ["分块 prefill", "分块预填充", "出字停顿", "chunked prefill", "ITL 尾延迟", "Sarathi-Serve"],
  },
  {
    href: "performance-analysis.html#distserve-attainment",
    title: "公开压测可以怎样换算成达标请求数？",
    aliases: ["DistServe", "达标吞吐", "SLO 达标", "goodput", "SLO attainment"],
  },
  {
    href: "inference-engine.html#kv-prefix-tail",
    title: "整个 prompt 都能命中，为什么还会重算一段？",
    aliases: ["前缀 尾段", "前缀缓存 尾段", "前缀缓存 重算", "prefix cache tail"],
  },
  {
    href: "efficient-inference.html#kv-cache-quantization",
    title: "同样是 2 bit，KV 缓存为什么要分开选分组？",
    aliases: ["KV 量化", "KV缓存量化", "KV 缓存量化", "KV分组量化", "KV cache quantization", "KIVI"],
  },
  {
    href: "decoding-algorithms.html#grammar-conditioning",
    title: "每步都保留合法候选，为什么仍会改变合法输出的比例？",
    aliases: ["语法 条件采样", "语法条件采样", "语法掩码", "grammar conditioning", "grammar-aligned decoding", "ASAp"],
  },
  {
    href: "generation-mechanisms.html#diffusion-guidance",
    title: "CFG 的逐步分布能预测采样终点吗？",
    aliases: ["CFG", "无分类器引导", "扩散 引导", "classifier-free guidance", "classifier free guidance"],
  },
  {
    href: "model-evaluation.html#release-decision",
    title: "哪一组题过不了线？",
    aliases: ["发布验收", "发布门槛", "这版能发吗", "关键切片", "非劣效", "允许退化", "non-inferiority", "release gate", "release decision"],
  },
  {
    href: "generation-mechanisms.html#flow-matching",
    title: "Flow Matching 怎样从配对样本学到速度场？",
    aliases: ["Flow Matching", "流匹配", "条件流匹配", "CFM", "速度场", "概率路径", "样本配对", "Flow Matching ODE"],
  },
  {
    href: "retrieval-project.html#rag-evidence-chain",
    title: "检索命中以后，答案能用到那条证据吗？",
    aliases: ["RAG 证据链", "RAG证据链", "上下文截断", "逐条引用", "证据归因", "RAG grounding", "retrieved evidence"],
  },
];

function normalize(value) {
  return value.normalize("NFKC")
    .toLowerCase()
    .replace(/[\p{Dash_Punctuation}−]/gu, "-")
    .replace(/\s+/gu, " ")
    .trim();
}

export function createWikiSearch(pageIndex, sectionTitles = {}) {
  const orderedPages = [...pageIndex].sort((a, b) => b.priority - a.priority);
  const pageTitles = new Map(orderedPages.map(({ href, title }) => [href, title]));
  const pages = orderedPages.map(entry => ({
    entry,
    text: normalize([entry.title, entry.summary, entry.terms].join(" ")),
  }));
  const sections = sectionSearchEntries.map(({ href, title, aliases }) => {
    const [page] = href.split("#");
    const summary = pageTitles.get(page) ?? "";
    const localizedTitle = sectionTitles[title] ?? title;
    const phrases = [localizedTitle, title, ...aliases].map(normalize);
    return {
      entry: { href, title: localizedTitle, summary },
      phrases,
      text: [...phrases, normalize(summary)].join(" "),
    };
  });

  return query => {
    const key = normalize(query);
    if (!key) return orderedPages;

    const terms = key.split(" ");
    const matches = ({ text }) => terms.every(term => text.includes(term));
    const directSections = [];
    const otherSections = [];
    for (const section of sections.filter(matches)) {
      const group = section.phrases.includes(key) ? directSections : otherSections;
      group.push(section.entry);
    }

    const matchedPages = pages.filter(matches).map(({ entry }) => entry);
    return [...directSections, ...matchedPages, ...otherSections];
  };
}
