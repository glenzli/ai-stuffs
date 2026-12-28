export const searchMetadata = {
  "retrieval-project.html": { summary: "真实中文段落、固定 BGE、BM25、Flat/IVF、候选重排与混合召回，附来源组配对区间和完整候选证据", terms: "真实 检索 实战 中文 embedding BGE BM25 RRF hybrid 融合 混合 并集 候选 覆盖 bootstrap 配对 证据 相关性 语义 召回 重排 Flat IVF 检索闭环 retrieval project", priority: 10 },
  "generalization-analysis.html": { summary: "同权重的 EOS 约束与位置扰动、长度支持扩展训练、三 seed 逐题预测与预算混杂", terms: "长度泛化 失败诊断 EOS 位置 外推 长序列 训练支持 generalization length position probe", priority: 10 },
  "text-training-project.html": { summary: "38 篇中文文档的 byte BPE、小模型训练、词频基线、逐文档误差、宏微平均、原始生成和新进程恢复", terms: "自然语言 中文 小模型 项目 从零训练 tokenizer BPE 数据 划分 损失 逐文档 宏平均 微平均 micro macro 基线 区间 生成 交付 text project language model resume", priority: 10 },
  "reproducibility-lab.html": { summary: "同 seed 同初值与输入的精度和顺序对照，定位首个可观察差异，保留历史未知原因", terms: "复现 差异 定位 seed 精度 浮点 数据顺序 reproducibility randomness divergence float32 float64", priority: 10 },
  "training-step-profile.html": { summary: "完整小模型 step 的前向、输出层、反向和更新耗时，精确分块 CE 的整步收益", terms: "完整训练 step 性能 瓶颈 实测 profiler CPU 吞吐 交叉熵 分块 full step profile", priority: 10 },
  "learning-run.html": { summary: "真实 decoder 学习曲线、teacher-forced loss、自由生成、独立组合与长度外推、恢复和缓存核验", terms: "learning run decoder reversal teacher forcing token accuracy exact match held out generalization seed checkpoint cache 学习 训练 反转 泛化 自由生成 未见组合 长度外推 拆分 恢复 实测 报告", priority: 10 },
  "training-failures.html": { summary: "同 checkpoint 与输入回放数值异常、过大学习率、有限但错位的监督，并核验受控修复", terms: "training failure replay anomaly NaN infinity checkpoint RNG labels alignment learning rate hooks activation RMS gradient 故障 回放 异常 首个差异 数值 监督 错位 修复 学习率", priority: 10 },
  "initialization-width.html": { summary: "深度、Norm 与残差的尺度实测，以及标准/μP 参数组、readout、坐标检查和保留宽度迁移", terms: "initialization width depth residual pre ln post ln layer norm RMS mup μP maximal update parameterization readout fan in coordinate check learning rate 初始化 宽度 深度 残差 尺度 参数组 方差 学习率迁移", priority: 10 },
  "batch-noise.html": { summary: "逐序列梯度、协方差迹、有无放回抽样和零均值边界，按消费 token 对齐的 batch 学习曲线", terms: "batch noise gradient covariance variance trace replacement finite population correction token budget scheduler sequence normalization 梯度噪声 批量 总体方差 抽样 有放回 无放回 相关 重复 零均值 学习效率 预算", priority: 10 },
  "chunked-cross-entropy.html": { summary: "分块 H×Wᵀ、稳定 LSE 与完整梯度重建：ignore_index、尾块、零监督、保存张量引用及 CPU 时间", terms: "chunked cross entropy output projection logits logsumexp LSE dH dW db ignore index tied weight saved tensors memory CPU 分块 交叉熵 输出投影 词表 梯度 重算 权重绑定 忽略标签 尾块 保存量", priority: 10 },
  "context-parallel.html": { summary: "序列分片、远端 KV、全局因果 mask、梯度归还与真实 Gloo 通信", terms: "CP SP context parallel ring attention sequence K V dK dV global softmax LSE gloo 上下文并行 序列分片 全局位置 梯度 归还 不等长", priority: 10 },
  "rl-update.html": { summary: "rollout 到参数梯度：行为策略、精确 KL、裁剪、mask、长度归一化和连续更新", terms: "PPO GRPO RL policy gradient old reference logprob logits clip KL detach reward rollout SGD 策略梯度 参数更新 裁剪 行为概率 长度", priority: 10 },
  "quantized-linear.html": { summary: "W8A8 整数矩阵乘、零点、scale、INT32 bias、饱和和整层输出误差", terms: "quantization W8A8 W4A16 int8 int32 int4 GEMM zero point bias requantization scale 量化 矩阵乘 零点 整数 累加 校准 重定标", priority: 10 },
  "paired-evaluation.html": { summary: "逐题配对 JSON、按组重采样、差值区间、精确置换和 checkpoint 选择偏差", terms: "paired bootstrap permutation seed JSON confidence interval p-value selection 评估 配对 统计 重采样 置信区间 置换 导入 选择偏差", priority: 10 },
  "ann-index.html": { summary: "IVF 候选列表、Flat 精确参考、编码版本与真实向量的来源过滤前后对照", terms: "ANN IVF Faiss Flat HNSW nprobe efSearch recall L2 index 索引 近似检索 候选 列表 质心 召回 版本 重建 metadata filter 过滤 后过滤 预过滤 来源 候选不足 空范围 min(10,M)", priority: 10 },
  "position-cache.html": { summary: "RoPE 旋转与完整 Transformer 的左右填充、next logits 读取列、有效缓存及固定后缀续算核验", terms: "rope rotary position cache position_ids cache_position KV mask padding prefill decode logits 位置 旋转 相对位置 缓存 增量 一致性 后缀 偏移 左填充 右填充 last-column length-index 正弦位置 物理列 逻辑位置 完整模型 实测", priority: 10 },
  "tensor-layout.html": {summary:"地址、stride、offset、视图共享、复制与无拷贝展平",terms:"tensor layout stride offset storage view reshape contiguous transpose slice 内存 布局 张量 步长 视图 转置 拷贝 连续 共享",priority:10},
  "engineering-check.html": {summary:"固定配置下核对数据、监督、形状、词表分片和 KV",terms:"quiz check exercise 练习 综合 理解检查 数据 监督 梯度 形状 缓存 通信 自测",priority:10},
  "backpropagation.html": { summary: "整层计算图、有限差分，以及独立 PyTorch 自动微分、更新与恢复对照", terms: "backprop VJP backward jacobian matrix gradient rmsnorm swiglu attention chain rule pytorch autograd framework cpu gloo 反向传播 梯度 计算图 雅可比 有限差分 整层 框架 对照 实验", priority: 10 },
  "packing-correctness.html": { summary: "多轮对话到 token、labels 与 mask；独立 packing、padding、跨样本泄漏及重复 shift 的数值对照", terms: "sft packing padding labels shift mask position ids chat template assistant eos bos 截断 零标签 多轮 模板 样本隔离 监督 边界", priority: 10 },
  "lora-mechanics.html": { summary: "LoRA 前向、A/B 与输入梯度、零初始化、更新、量化底座和合并输出核验", terms: "lora qlora adapter gradient merge frozen detach no_grad initialization int4 quantization 低秩 冻结 梯度 初始化 合并 底座 量化", priority: 10 },
  "numerical-computing.html": { summary: "浮点舍入、稳定归一化、完整混合精度更新与 NVFP4 原生训练", terms: "float fp16 bf16 fp32 ULP numerical stable softmax logsumexp AMP scaler unscale clipping overflow accumulation 数值 浮点 舍入 下溢 上溢 累加 NaN 精度 混合精度 梯度缩放 跳步 更新 FP4 NVFP4 E2M1 E4M3 MXFP8 原生训练 块缩放 Nemotron Super", priority: 10 },
  "attention-kernels.html": { summary: "FlashAttention 怎样分块重算，LoD 又怎样用摘要表示部分 KV", terms: "FlashAttention tile online softmax attention kernel block SRAM HBM backward LSE logsumexp dq dk dv 分块 在线 归一化 反向 重缩放 重算 空行 梯度累加 LoD Attention 计数校正 KV 摘要", priority: 10 },
  "distributed-execution.html": { summary: "两卡列行分片的前后向张量和四种集合通信", terms: "TP tensor parallel column row allreduce allgather reducescatter alltoall nccl 张量并行 多卡 分片 行并行 列并行 通信 vocab parallel cross entropy 词表并行 目标token 归约", priority: 10 },
  "activation-checkpointing.html": { summary: "激活重算与全局负例梯度缓存：表示梯度、RNG 重放、参数 VJP 和保存量", terms: "activation checkpointing rematerialization recompute lifetime RNG GradCache gradient cache VJP 激活 重算 检查点 生命周期 峰值 内存 dropout 梯度缓存 全局负例 随机状态", priority: 10 },
  "decoding-algorithms.html": { summary: "采样与搜索，以及随机流归属、批次重排和暂停后游标恢复", terms: "decode decoding greedy beam search topk topp nucleus temperature grammar JSON logits mask 采样 解码 搜索 语法 约束 温度 停止 seed rng generator 随机流 请求 身份 槽位 重排 游标 恢复", priority: 10 },
  "uncertainty-calibration.html": { summary: "回答覆盖、错误率、Brier/ECE、语义熵与稳定错误", terms: "uncertainty calibration semantic entropy brier ECE hallucination confidence selective risk coverage 置信 幻觉 不确定性 校准 语义熵 拒答 回答门槛", priority: 10 },
  "continual-learning.html": { summary: "梯度干扰、保留评估与机器遗忘的反事实重训", terms: "continual forgetting retention gradient conflict pcgrad replay EWC Fisher unlearning TOFU MUSE 干扰 遗忘 机器遗忘 梯度冲突 持续学习 重放 可塑性 稳定性 反事实 重训 删除训练数据", priority: 10 },
  "learning-mechanisms.html": { summary: "归纳头、上下文规则选择的贝叶斯对照、SAE 与激活干预", terms: "in-context learning ICL induction head circuit tracing Bayesian posterior prior 规则选择 贝叶斯 先验 示范证据 superposition SAE probe patching Delta-Crosscoder abliteration refusal steering XSTest 上下文学习 归纳头 机制解释 可解释性 特征 叠加 消融 激活替换 稀疏自编码器 随机基线 神经元组 拒答 误拒答 风险判断 激活投影 去拒答", priority: 10 },
  "training-environments.html": { summary: "环境、验证器、Moonshot PARL 与 Microsoft Agent Lightning", terms: "environment verifier SWE-Gym reward sandbox simulation 训练环境 可解性 任务生成 验证器 状态 副作用 课程 环境隔离 PARL Kimi Moonshot 并行 编排 CriticalSteps Agent Lightning Microsoft harness 微软 rollout 归约", priority: 10 },
  "finetuning-recipe.html": { summary: "数据条数、模板与监督、epoch/packing/batch 账本、LoRA/QLoRA 参数与数据学习曲线", terms: "finetune sft lora qlora rank alpha target modules 微调 配方 一万条 几千条 数据量 样本数 轮数 epoch packing batch 监督 token 学习曲线 sampler drop_last worker rank 补样 丢尾 重复 数据分发 base instruct", priority: 10 },
  "grokking.html": { summary: "模加法小模型的训练曲线、延迟泛化、傅里叶回路和频率干预", terms: "grokking modular addition mechanistic interpretability Fourier ablation 模加法 模运算 傅里叶 周期 能量 投影 演算法 算法 延迟泛化 权重 快照 消融", priority: 11 },
  "reverse-facts.html": { summary: "事实反问的反转诅咒、正向候选评分与双向微调", terms: "reversal curse reverse facts inverse relation lookup rank SFT 反转诅咒 正反方向 逆关系 反向读出 双射 新事实 微调 双向训练 候选排名 反问 倒查", priority: 11 },
  "finetuning-linearization.html": { summary: "微调位移的一阶误差、固定雅可比训练、输出头和常规模型的生成比较", terms: "fine-tuning linearization tangent kernel NTK Jacobian feature learning 微调 线性化 雅可比 切线 核 特征学习 冻结骨干 对照 参数位移", priority: 11 },
  "finetuning-attribution.html": { summary: "微调前后事实与格式对照、梯度归因、替换样本重训与激活替换实测", terms: "SFT data attribution influence gradient TracIn LESS counterfactual activation patching 微调 数据归因 梯度归因 梯度相似 样本影响 事实 格式 反事实 重训 泛化 改写 激活替换 实测", priority: 11 },
  "model-editing.html": { summary: "ROME、保留空间、秩一权重编辑与自由生成实测", terms: "model editing knowledge editing ROME MEMIT AlphaEdit MQuAKE RULE-EDIT rank-one null space 权重编辑 知识编辑 秩一 局部性 零空间 保护 目标 logit 改写 多跳 回归 实测", priority: 11 },
  "optimization-dynamics.html": { summary: "AdamW、逐头 Muon、表参数 L2 均衡更新与 WSD 平均", terms: "optimizer adamw momentum sgd beta initialization warmup clipping mup μp 优化器 更新 动量 稳定性 学习率 初始化 spike Muon SVD Newton Schulz 正交化 奇异值 矩阵优化器 WSD warmup stable decay checkpoint averaging merging 检查点 平均 权重 读出 保存间隔 head-wise Sinkhorn balanced updates L2 Nesterov embedding 稀疏梯度 零梯度 历史动量 屏蔽 逐头", priority: 9 },
  "parallel-correctness.html": { summary: "完整 Transformer 的真实累积/DDP 更新、变长监督分母、尾窗口与空监督，以及跨卡负例、全局范数和协调跳步", terms: "ddp loss reduction weighted mean accumulation no_sync token contrastive infonce all-gather detach negative gradcache global norm clip gradient shards replicated 全局 梯度累积 实测 Transformer AdamW 尾窗口 多卡 分母 归一化 空标签 对比学习 全局负例 表示梯度 范数 裁剪 复制 跳步 溢出", priority: 10 },
  "performance-analysis.html": { summary: "Roofline 与真实 CPU 实验：未插桩耗时、保存张量引用、profiler、逻辑成本和报告读取", terms: "performance roofline gemm flops hbm bandwidth mfu hfu profiler trace saved tensors report 吞吐 瓶颈 带宽 性能 算术强度 重算 实测 测量 报告 内存 保存量", priority: 9 },
  "engineering-cases.html": { summary: "多卡方向错误、过滤偏差、MoE 等待、奖励与能力的诊断", terms: "case diagnose debugging ablation 多卡 过滤 MoE 奖励 案例 诊断 控制变量 排查 证据", priority: 9 },
  "generation-mechanisms.html": { summary: "自回归、MTP 多偏移训练、扩散与潜在表示目标", terms: "autoregressive 自回归 diffusion difussion 扩散 denoising latent JEPA J-Space 潜在空间 MTP multi token prediction 多token 多步预测 多偏移 共享骨干 标签 梯度 归约", priority: 10 },
  "reasoning-compute.html": { summary: "CoT 与可见 thinking、J-space 内部表示、监督推理、验证器与推理预算", terms: "cot chain of thought thinking 思维链 思考 reasoning verifier test time compute latent coconut J-space JSpace Jacobian Anthropic 推理 RLVR pass@k CoT-Pass 能力边界 过程正确 采样效率 状态跟踪 中间状态 占位符 循环推理 长度外推 filler", priority: 10 },
  "multimodal.html": { summary: "图像 patch、原生多模态联合训练、Qwen3-Omni 与流式时间线", terms: "multimodal 多模态 vision vlm image audio video connector projector 视觉 音频 视频 streaming Thinker Talker codec Qwen3 Omni 流式 首包 队列 原生", priority: 9 },
  "agents-context.html": { summary: "工具调用、上下文压缩、证据记忆、冲突更新与持续学习", terms: "agent tool context memory rag 工具 上下文 记忆 轨迹 环境 compaction continual test time training 持续学习 压缩 约束 遗忘 prompt injection 提示注入 授权 信任", priority: 9 },
  "distillation-data.html": { summary: "教师、学生轨迹、Encore 复用与 NVIDIA 多教师 On-Policy Distillation", terms: "teacher student distillation synthetic data 蒸馏 教师 合成 数据 软标签 on-policy opd reverse kl forward 前缀 轨迹 恢复 遗忘 MOPD NVIDIA Nemotron Ultra 多教师 中间权重 Encore rollout reuse 轨迹复用 采样锚定", priority: 9 },
  "efficient-inference.html": { summary: "量化、精确投机验收、MTP boosting 与 DSpark 验收预算", terms: "quantization int4 int8 fp8 awq gptq ptq qat 量化 校准 speculative draft residual distribution rejection 投机 解码 采样 残差 概率分布 接受 拒绝 MTP boosting Nemotron 3.5 LK losses Nebius 草稿头 冻结 蒸馏 状态混合 接受率 DSpark STS confidence verification budget 条件接受率 前缀存活 预计产出 验收长度 选择偏差 调度成本", priority: 9 },
  "index.html": {
    "summary": "从反转 A B C 开始，看符号怎样进入模型",
    "terms": "overview 表示 token id embedding pipeline 反转 符号 学习",
    "priority": 10
  },
  "training-engineer-guide.html": {
    "summary": "从小模型的两次实际预测开读，也可以按问题查阅",
    "terms": "guide 训练工程师 排查 contract 问题 方向 学习实验 故障回放 初始化 宽度 batch 梯度噪声 分块交叉熵",
    "priority": 10
  },
  "engineering.html": {
    "summary": "跟一次参数更新，看看多张卡各自读什么、算什么",
    "terms": "engineering dataloader batch tokens update zero 显存 oom 故障",
    "priority": 9
  },
  "training.html": {
    "summary": "输入、查表、正负样本、损失、梯度与 SGD",
    "terms": "gather scatter cross entropy sgns word2vec gradient 梯度",
    "priority": 9
  },
  "transformer-anatomy.html": {
    "summary": "QKV、Gated Attention 输出门、参数量、MoE 负载与分派",
    "terms": "qkv residual rmsnorm swiglu dense moe parameter weights dispatch combine permutation alltoall 参数 权重 专家 分派 逆排列 容量 门控 梯度 Loss-Free Balancing auxiliary loss free bias router load balance 负载均衡 序列辅助项 分模态 correction 历史 因果 Gated Attention Qwen3-Next output gating 输出门 head-specific headwise elementwise sigmoid SDPA G1 饱和 attention sink KV 裁剪",
    "priority": 9
  },
  "inference-engine.html": {
    "summary": "从第一个 token 开始，跟踪哪些位置进入缓存，以及请求怎样共享算力",
    "terms": "prefill decode kv cache ttft tpot gqa mqa paged attention serving 调度 连续批 请求队列 前缀缓存 引用计数",
    "priority": 9
  },
  "data-tokenizer.html": {
    "summary": "规范化、质量筛选、去重、污染隔离、Tokenizer 与混合预算",
    "terms": "data tokenizer bpe unigram utf8 dedup contamination mixture fineweb filter curation 数据 清洗 质量 过滤 去重 poisoning 投毒 后门 提示注入 数据安全 BPE merge 合并 词频",
    "priority": 8
  },
  "model-evaluation.html": {
    "summary": "核对任务指标、判分器误差和训练奖励，看看模型究竟改进了什么",
    "terms": "eval evaluation metric recall mrr ndcg f1 contamination confidence generalization early stopping 泛化 训练好了 过拟合 停止 评估 judge grader pass^k pass@k 判分器 混淆矩阵 可靠性 harness 训练声明 一手来源 披露边界 复现 Rubrics as Rewards RaR Scale 显式 隐式 评分标准 权重 聚合 PostTrainBench-Pro 自主后训练 递归自我改进 DeepSeek 1214 GPU 小时 ROR Reader Outcome Rewards Decision Assistants Brier 长篇预测 读者结果奖励",
    "priority": 8
  },
  "posttraining.html": {
    "summary": "后训练目标与近期公司公开训练技术导航",
    "terms": "posttraining sft dpo preference 后训练 近期 公开 训练技术 DeepSeek Self-Feedback RLSF SAPO QwenGyre PARL Agent Lightning MOPD",
    "priority": 8
  },
  "rl-posttraining.html": {
    "summary": "PPO/GRPO、自反馈、三策略采样校正、GSPO/SAPO 与长轨迹训练",
    "terms": "rlhf ppo grpo rlvr reward hacking verifier rlaif preference dapo areal entropy staleness off-policy old behavior 策略 异步 裁剪 熵 陈旧度 全对 全错 Self-Feedback RLSF 自反馈 DeepSeek GSPO SAPO QwenGyre 门控 弹性 调度 rollout correction importance sampling TIS RS verl proximal bypass 采样校正 三策略 分布差异 重要性采样 关键决策 逐步替换 策略分歧 等预算搜索 verifier",
    "priority": 8
  },
  "architecture-variants.html": {
    "summary": "注意力、GDN/KDA 序列状态、残差聚合与 Loop 深度循环",
    "terms": "mha mqa gqa mla sparse window rope swiglu moe ssm hybrid 变体 mHC hyper connections Sinkhorn Knopp doubly stochastic Single-Pass Mega-mHC 残差 混合 双随机 行和 列和 Jacobian 系数 移位 Gated DeltaNet GDN Kimi Linear KDA Qwen3.5 delta rule recurrent state chunk training detach 仿射 分块 跨块梯度 循环状态 写入 遗忘门 逐通道 衰减 缓存回滚 Attention Residuals AttnRes Full Block pseudo query 深度注意力 深度来源 两阶段合并 结构分块 执行分块 RMS键 Loop Looped Transformer LoopLM recurrent depth 深度循环 GLM-5.4 Dory 2.0 深度自蒸馏",
    "priority": 8
  },
  "scaling-laws.html": {
    "summary": "算力有限时，怎样在模型、语料和推理预算之间分配",
    "terms": "scaling chinchilla compute nd tokens epochs inference budget 幂律 推导 最优分配 微分 预算 TRIP Thoughtful Prediction 语料效率 等损失 继续预训练",
    "priority": 8
  },
  "model-case-studies.html": {
    "summary": "公开结构、跨层 KV 与 Engram 查表门控及梯度",
    "terms": "bert llama mistral mixtral deepseek mamba model cards 模型案例 V4.1 Flash CSA2 CED cross layer KV reuse FP4 Engram mHC 跨层复用 压缩 SWA replay lookup hashed ngram conditional memory 查表 门控 碰撞 重复地址 稀疏 参数 梯度",
    "priority": 8
  },
  "transformer-lab.html": {
    "summary": "沿着 SEP 的位置追踪一次前向，从查表到给候选符号打分",
    "terms": "transformer architecture map qkv residuals 架构",
    "priority": 8
  },
  "transformer-evolution.html": {
    "summary": "2017 到现代 decoder 的结构与系统变化",
    "terms": "history evolution preln rmsnorm rope swiglu gqa 演化",
    "priority": 7
  },
  "training-systems-deep.html": {
    "summary": "并行、FSDP 参数生命周期与 DualPipe 的依赖/通信重叠",
    "terms": "fsdp deepspeed tensor parallel pipeline expert context precision bf16 fp8 activation collective gpipe 1f1b allgather reducescatter reshard prefetch 空泡 流水线 调度 参数生命周期 预取 分片 显存峰值 DualPipe overlap dgrad wgrad DAG 双向 计算 通信 占用 依赖 权重梯度 输入梯度 激活存活",
    "priority": 7
  },
  "model-artifacts.html": {
    "summary": "checkpoint 恢复实测、GPU 初始化指纹、任务向量与参数等价",
    "terms": "checkpoint safetensors config optimizer scheduler rng manifest resume restart cpu lab Philox GPU embedding forensics task vector model merging 工件 恢复 断点 轨迹 随机状态 数据游标 小模型 实验 初始化 指纹 权重取证 权重差分 任务向量 模型合并 参数等价 神经元置换 参数对齐 权重平均 权重空间 re-basin",
    "priority": 7
  },
  "representation.html": {
    "summary": "one-hot、词向量、上下文表示、句向量与原则",
    "terms": "onehot lsa word2vec glove fasttext bert sbert simcse embedding history",
    "priority": 7
  },
  "lab.html": {
    "summary": "chunk、cosine、top-k、reranker 与 RAG",
    "terms": "rag retrieval chunk cosine topk rerank ann index 检索",
    "priority": 7
  },
  "representation-deep.html": {
    "summary": "pooling、各向异性、Matryoshka 与向量接口",
    "terms": "pooling cls mean anisotropy whitening matryoshka normalize 句向量",
    "priority": 7
  },
  "training-deep.html": {
    "summary": "gather/scatter、InfoNCE、SGNS、温度与权重绑定",
    "terms": "infonce sgns temperature hard negative weighted tied embedding gradient 梯度 交叉熵 推导 p-y softmax 导数",
    "priority": 7
  },
  "posttraining-deep.html": {
    "summary": "SFT mask、DPO、reference、LoRA 与可训练范围",
    "terms": "sft dpo reference lora adapter freeze mask 后训练",
    "priority": 7
  },
  "frontier.html": {
    "summary": "自回归、扩散、CoT、Teacher、多模态、Agent、量化与规模规律入口",
    "terms": "frontier modern ai scaling rl model cases 前沿 现代 人工智能 决策",
    "priority": 7
  },
  "deep-dive.html": {
    "summary": "全书章节目录、技术专题与可核验的实验档案",
    "terms": "table of contents book chapter 学习路径 目录 正文 复现 泛化 实测 实验 来源 核验 重跑 padding ddp 检索过滤",
    "priority": 10
  },
  "simulator.html": {
    "summary": "可选的 InfoNCE 二维动态实验",
    "terms": "simulator simulation dynamic infonce training loss recall 模拟",
    "priority": 5
  }
};
