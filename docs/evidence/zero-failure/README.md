# 零失败与发布样本量

正文位于 `model-evaluation.html#zero-failure-bound`。在仓库根目录用 Python 标准库复算。

```sh
python3 scripts/check-zero-failure.py
```

`inputs.json` 固定单侧显著性水平、样本量、目标失败率和切片数量。脚本核对页面两张表，并用精确有理数分别检查最小样本量与少一个样本量是否落在目标的两侧。完全相关的复制示例对照 100 个独立提示与 1,000 条日志记录。

独立、同失败率的固定样本量二项模型下，所有试验不失败的概率为 `(1-p)^n`。零事件的单侧上界通过令该概率等于 `alpha` 得到。对多个预先定义的上界，等分 `alpha` 是保证同时覆盖的一种保守设计。真实流量分布、数据漂移和评测选择过程需要单独说明。

参见 [Hanley 与 Lippman-Hand，1983](https://jhanley.biostat.mcgill.ca/c607/ch08/zero_numerator.pdf#page=2) 的零计数推导与 [NIST 精确二项置信区间](https://itl.nist.gov/div898/software/dataplot/refman2/auxillar/exacbici.htm)。
