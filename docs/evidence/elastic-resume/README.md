# 跨 rank 数恢复后的下一次更新

正文位于 `training-systems-deep.html#elastic-checkpoint-resume`。在仓库根目录用已安装 `scripts/framework-requirements.txt` 的 Python 3.12 环境运行：

```sh
.venv-framework/bin/python -B scripts/check-elastic-resume.py
```

两个 CPU 进程使用 Gloo 在本机通信。脚本从 `inputs.json` 读取 20 条固定样本和训练配置，在临时目录生成 DCP 分片和连续训练对照。`results.json` 保存 Python 3.12.13、PyTorch 2.9.0、arm64 下记录的实测值。复算核对输入哈希、每个分支后续三步的样本、有效标签数、学习率和数值结果，并核对正文表格。

## 保存与重放

- 两个 DDP rank 各消费两个样本，按全局有效标签数计算梯度。更新两次后，权重和 Adam 的一、二阶矩以 `DTensor(Shard(0))` 交给 DCP。保存内容还有 Adam 参数步数、当前学习率、scheduler 状态与全局样本游标。
- 单进程根据相同模型配置分配完整张量，通过 DCP 读取。加载后的 64 个张量与保存点逐值比较，包括权重、两个矩和步数。第一个恢复 batch 消费样本 8–11，两组有效标签数为 6 和 11，最后一个有效目标是 EOS 时同样计数。
- 四个恢复分支都与连续执行的双 rank 训练对比。完整恢复的三步参数最大绝对差为 4.40e-16。三种干预分别重置 Adam、从上一全局 batch 开始重复消费、按两组均值等权反传。每个分支都以相同规则报告更新前的全局 token 平均 loss。`gradient_diff`、`model_diff` 和 `adam_diff` 分别取所有梯度、更新后权重及 Adam 张量坐标的最大绝对差，`adam_diff` 也计入步数差。

参考 [PyTorch 2.9 Distributed Checkpoint 文档](https://docs.pytorch.org/docs/2.9/distributed.checkpoint.html) 的读取端重分片与提前分配目标缓冲区。这个对照使用 CPU float64、固定样本、零 dropout，在完整更新后保存。边界外续训、随机数重分配、GPU FSDP、累积途中与故障重启需要各自的任务对照。
