# 生命周期 FLOPs 交叉点

正文位于 `scaling-laws.html#lifetime-flops`。在仓库根目录用 Python 标准库运行。

```sh
python3 scripts/check-lifetime-flops.py
```

输入取自 [Sardana 等，ICML 2024](https://proceedings.mlr.press/v235/sardana24a.html) 的 [arXiv v3 式 3 和表 2](https://arxiv.org/pdf/2401.00448v3#page=14)。脚本使用 200B 与 1T 推理 token 两行展示的参数、训练 token 和目标拟合 loss。按 `6ND+2NT` 用十进制数重算总量，把推理量置零可得到训练项。求两条成本直线的交点，检查交点处等式及左右各 1B token 处的大小关系。

论文给出的 FLOP 降幅与显示值复算并列保存。50B 推理 token 行的显示值导出约 `2.410464e18` FLOPs，与原表 `2.41e20` 相差约两个数量级。这项记录只展示公开数字与指定公式的差异，参数单位的解释待原作者澄清。

输入和输出 token 按同样的 2N 单位计算。每对比较固定两个方案，交叉点是这一近似下的推导值。作者的原表为等拟合损失的选型估计。实际吞吐、成本和任务质量需分别验证。
