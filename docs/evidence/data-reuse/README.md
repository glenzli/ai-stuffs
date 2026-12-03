# 固定语料池下的重复训练

正文位于 `scaling-laws.html#data-reuse-scaling`。在仓库根目录用 Python 标准库运行。

```sh
python3 -B docs/evidence/data-reuse/check.py
```

按 JMLR 2025 正式发表版本，式 5 的 `R_D=D/U_D−1` 从第二遍开始计数。复算取参数和数据项一同折减的版本，使用式 18 显示的衰减尺度 `R_D*=15.4` 和指数 `β=0.35`。表 1 同一拟合行的尺度显示到四位小数，为 15.3878。[Muennighoff 等，Scaling Data-Constrained Language Models](https://jmlr.org/papers/v26/24-1000.html) · [式 5](https://jmlr.org/papers/volume26/24-1000/24-1000.pdf#page=5) · [表 1、式 18](https://jmlr.org/papers/volume26/24-1000/24-1000.pdf#page=29)

脚本以百万 token 为单位，逐行复算固定 1 亿唯一 token 时的有效量、平均有效比例和末端边际值。它用有限差分核对导数，用等比的逐遍增量复核累积量，并检查半衰点、固定数据池的极限、扩大数据池的示例与页面数字。

等预算例固定模型大小和 4 亿处理 token。按 `6ND` 估算，两种配置的 FLOPs 相同。2.52% 是有效 token 进入数据项后的相对差异。完整拟合还包括与参数、唯一数据量有关的容量项和常数项。该表为公式复算。作者的留出集实测与参数化拟合在图 10 各自标明。[论文 §6、图 10](https://jmlr.org/papers/volume26/24-1000/24-1000.pdf#page=14)
