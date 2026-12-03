# Top-k 蒸馏的尾部概率

正文位于 distillation-data.html#distillation-tail。在仓库根目录执行，只需要 Python 3 标准库。

```sh
python3 -B docs/evidence/distillation-tail/check.py
```

脚本内固定教师分布、学生分布和保留索引，用有理数构造概率并用自然对数计算 KL。它核对正文两行表格、两个 KL 分解式、完整 KL 与尾部桶 KL 的 16 个梯度分量，以及三个零概率边界。尾部互换时，头部条件 KL 和尾部桶 KL 都为 0，完整 KL 为 0.3516 nat。只改变头尾总量时，头部条件 KL 仍为 0，尾部桶 KL 与完整 KL 均为 0.0915 nat。

四候选示例核验的是固定前缀上的目标函数和梯度。论文的语言建模损失来自作者公开实验。软标签目标见 [Hinton 等，2015，v1 §2](https://arxiv.org/pdf/1503.02531v1#page=2)。尾部桶的实际使用及训练对照见 [Anshumann 等，ACL 2025，§3.2 与表 2](https://aclanthology.org/2025.acl-long.885.pdf#page=4) 和[附录 A.5](https://aclanthology.org/2025.acl-long.885.pdf#page=16)。
