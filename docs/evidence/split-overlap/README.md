# 训练与评测的近重复候选核验

正文位于 `model-evaluation.html#split-overlap`。在仓库根目录复算只需要 Python 标准库。

```sh
python3 scripts/check-split-overlap.py
```

`inputs.json` 固定 12 条人工构造的英语句子及所属切分。统一 Unicode NFKC 与大小写后取字母数字词，构造二词片段集合。`results.json` 保存规范化全文哈希、全部 66 对的精确 Jaccard、35 个跨切分对的候选读数，以及达标图的连通簇和短文包含率。

以 Jaccard ≥ 3/5 作为本次字面复核规则。MinHash 签名取 16 组有盐 SHA-256 中各自的最小值，两种分带共享完全相同的签名。2×8 少报 1 个达标的跨切分对，8×2 在固定语料上找齐 3 个，同时给出 2 个未达标候选。连通分组用穷举达标边构图，桥接文档所在簇穿越训练和评测。短片段 `snippet-eval` 的片段全部出现在 `guide-train`，Jaccard 仍只有 2/9。

默认命令复算全部读数并核对网页表格。`--record` 只写入不存在的结果文件。参见 [FineWeb v1 §3.4 与附录 D.1](https://arxiv.org/html/2406.17557v1) 的分带与概率定义，以及 [Lee 等，ACL 2022](https://aclanthology.org/2022.acl-long.577/) 的去重研究。这个小语料验证字面规则与切分逻辑。语义改写、跨语言重合和真实数据的阈值选择需要另行标注与验证。
