# 离线复算索引

站内入口为「稳定与复现 → 按问题选择一个离线复算」，锚点是 `reproducibility-lab.html#offline-checks`。这些对照把固定输入与预期结果保存在仓库里。可先选一项，从对应说明运行命令。

| 对照 | 页面位置 | 本地运行条件 |
| --- | --- | --- |
| [流式数据、洗牌缓冲与预取](streaming-resume/README.md) | `data-tokenizer.html#streaming-resume` | Python 标准库 |
| [QSA 训练目标、选块覆盖与误差界](qsa-indexer/README.md) | `architecture-variants.html#qsa-indexer` | Python 标准库 |
| [Deletion Tuning 的同置零数对照](deletion-tuning/README.md) | `posttraining.html#deletion-tuning` | PyTorch CPU |
| [DPO 似然位移](dpo-displacement/README.md) | `posttraining-deep.html#dpo-likelihood` | Python 标准库 |
| [候选选择与代理奖励](reward-selection/README.md) | `model-evaluation.html#reward-overoptimization` | Python 标准库 |
| [训练与评测的近重复检查](split-overlap/README.md) | `model-evaluation.html#split-overlap` | Python 标准库 |
| [零失败与独立评测样本量](zero-failure/README.md) | `model-evaluation.html#zero-failure-bound` | Python 标准库 |
| [不同 rank 数读取 checkpoint 并续训](elastic-resume/README.md) | `training-systems-deep.html#elastic-checkpoint-resume` | PyTorch CPU 与本机 Gloo |
| [公开选型表格的生命周期 FLOPs](lifetime-flops/README.md) | `scaling-laws.html#lifetime-flops` | Python 标准库 |
| [开环与闭环压测](serving-load/README.md) | `performance-analysis.html#serving-load` | Python 标准库 |
| [DistServe 达标率和吞吐复算](distserve-slo/README.md) | `performance-analysis.html#distserve-attainment` | Python 标准库 |

标准库脚本可用 Python 3.10 或更新版本。PyTorch 项的依赖见 [框架环境清单](../../scripts/framework-requirements.txt)，保存的实测报告列出了实际版本。跨 rank 实验用两个子进程在本机回环通信。默认复算会读取已冻结的证据与页面，适合检查读数是否仍一致。

完整训练、独立评估和外部工件的来源、准备条件及预检命令见 [实验复现指南](../reproducing-experiments.md)。
