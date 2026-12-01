# 带洗牌与预取的数据流恢复

正文位于 `data-tokenizer.html#streaming-resume`。从仓库根目录复算只需要 Python 标准库。

```sh
python3 scripts/check-streaming-resume.py
```

`inputs.json` 固定三个有序 shard 的记录、容量、组批、预取量和学习率。样本 ID 由 shard ID 和行号组成。缓冲槽按计数器驱动的 SHA-256 伪随机流选择，缓存满时每发出一条便补入下一条，源耗尽时直接收缩缓冲。该规则是本实验的完整定义。

`results.json` 保存数据身份与配置哈希、序列化保存点、连续运行的每批样本及参数、四种恢复轨迹。两批已更新，另有两批已预取时，源指针为 16，已从 shuffle 缓冲交付 12 条。保留源游标而遗漏缓冲会跳过 4 条，遗漏预取队列会跳过 6 条。把随机计数重置为零保持样本覆盖，但改变后续批次。更新规则为 `θ ← θ − (θ − mean(y))/4`，用 `Fraction` 核对每次更新。

脚本还枚举从开头到结尾的完整更新边界，对每个边界尝试 0–2 个可用预取批次，逐批核对恢复结果。从其他顺序读相同 shard 时，源身份校验会拒绝加载。默认命令逐值核对冻结结果和网页读数。`--record` 只写入尚不存在的结果文件。

[Hugging Face Datasets 4.8.4 流式文档](https://huggingface.co/docs/datasets/v4.8.4/en/stream#save-a-dataset-checkpoint-and-resume-iteration) 描述了 shard 游标及 shuffle 缓冲恢复的版本限制。本站用纯 Python 单流算例说明边界，实际 DataLoader 的多进程、变长 packing 和存储一致性需要在具体版本下验证。
