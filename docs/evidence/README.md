# 离线复算索引

站内入口为「稳定与复现 → 按问题选择一个离线复算」，锚点是 `reproducibility-lab.html#offline-checks`。这些对照把固定输入与预期结果保存在仓库里。可先选一项，从对应说明运行命令。

| 对照 | 页面位置 | 本地运行条件 |
| --- | --- | --- |
| [流式数据、洗牌缓冲与预取](streaming-resume/README.md) | `data-tokenizer.html#streaming-resume` | Python 标准库 |
| [来源配比与训练 loss](loss-mixture/README.md) | `training-failures.html#loss-mixture-shift` | Python 标准库 |
| [QSA 训练目标、选块覆盖与误差界](qsa-indexer/README.md) | `architecture-variants.html#qsa-indexer` | Python 标准库 |
| [MoE 路由组与专家容量](moe-capacity/README.md) | `architecture-variants.html#moe-routing-capacity` | Python 标准库 |
| [Deletion Tuning 的同置零数对照](deletion-tuning/README.md) | `posttraining.html#deletion-tuning` | PyTorch CPU |
| [DPO 似然位移](dpo-displacement/README.md) | `posttraining-deep.html#dpo-likelihood` | Python 标准库 |
| [蒸馏 Top-k 与尾部总概率](distillation-tail/README.md) | `distillation-data.html#distillation-tail` | Python 标准库 |
| [候选选择与代理奖励](reward-selection/README.md) | `model-evaluation.html#reward-overoptimization` | Python 标准库 |
| [训练与评测的近重复检查](split-overlap/README.md) | `model-evaluation.html#split-overlap` | Python 标准库 |
| [零失败与独立评测样本量](zero-failure/README.md) | `model-evaluation.html#zero-failure-bound` | Python 标准库 |
| [评估题量与同题重复预算](eval-budget/README.md) | `paired-evaluation.html#pe-budget-allocation` | Python 标准库 |
| [Pass@k 的采样协议与题间聚合](pass-at-k/README.md) | `model-evaluation.html#pass-at-k-protocol` | Python 标准库 |
| [发布门槛与配对验收](release-decision/README.md) | `model-evaluation.html#release-decision` | Python 标准库 |
| [共形预测的整体与稀有组覆盖](conformal-coverage/README.md) | `uncertainty-calibration.html#conformal-coverage` | Python 标准库 |
| [不同 rank 数读取 checkpoint 并续训](elastic-resume/README.md) | `training-systems-deep.html#elastic-checkpoint-resume` | PyTorch CPU 与本机 Gloo |
| [激活检查点的位置与峰值](checkpoint-placement/README.md) | `activation-checkpointing.html#checkpoint-placement` | Python 标准库 |
| [公开选型表格的生命周期 FLOPs](lifetime-flops/README.md) | `scaling-laws.html#lifetime-flops` | Python 标准库 |
| [受限语料的重复训练与边际收益](data-reuse/README.md) | `scaling-laws.html#data-reuse-scaling` | Python 标准库 |
| [开环与闭环压测](serving-load/README.md) | `performance-analysis.html#serving-load` | Python 标准库 |
| [分块 prefill 与出字停顿](prefill-stalls/README.md) | `inference-engine.html#prefill-stalls` | Python 标准库 |
| [DistServe 达标率和吞吐复算](distserve-slo/README.md) | `performance-analysis.html#distserve-attainment` | Python 标准库 |
| [Prefix cache 的尾段重算](kv-prefix-tail/README.md) | `inference-engine.html#kv-prefix-tail` | Python 标准库 |
| [KV 量化分组、注意力误差与字节](kv-cache-quantization/README.md) | `efficient-inference.html#kv-cache-quantization` | Python 标准库 |
| [检索候选、上下文与答案引用](rag-evidence-chain/README.md) | `retrieval-project.html#rag-evidence-chain` | Python 标准库 |
| [语法掩码与完整序列的条件采样](grammar-conditioning/README.md) | `decoding-algorithms.html#grammar-conditioning` | Python 标准库 |
| [CFG 的逐时刻分布与采样终点](cfg-marginals/README.md) | `generation-mechanisms.html#diffusion-guidance` | Python 标准库 |
| [Flow Matching 的训练速度与采样](flow-matching/README.md) | `generation-mechanisms.html#flow-matching` | Python 标准库 |

标准库脚本可用 Python 3.10 或更新版本。PyTorch 项的依赖见 [框架环境清单](../../scripts/framework-requirements.txt)，保存的实测报告列出了实际版本。跨 rank 实验用两个子进程在本机回环通信。默认复算会读取已冻结的证据与页面，适合检查读数是否仍一致。

完整训练、独立评估和外部工件的来源、准备条件及预检命令见 [实验复现指南](../reproducing-experiments.md)。
