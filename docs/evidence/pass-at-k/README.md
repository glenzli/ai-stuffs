# Pass@k 的题间聚合与采样协议

页面在 model-evaluation.html 的 pass-at-k-protocol 小节。在仓库根目录可直接用 Python 标准库复算。

    python3 -B docs/evidence/pass-at-k/check.py

脚本用分数枚举四次尝试可能的成败序列。两道题等权，先求每道题前 k 次至少成功一次的概率，再求平均。对三种可交换协议，它检查不放回的组合估计量在 k=1 到 4 的期望。最后枚举固定「错、错、错、对」日志的所有两元素子集，与实际前两次比较。

页内各读数由这些固定概率构造。HumanEval 论文附录用同题独立同分布的二项模型证明组合估计量无偏。本站用均匀子集和可交换性解释这一条件的推广，并区分题间聚合和有序轨迹。[Chen 等 v2，§2.1](https://arxiv.org/pdf/2107.03374v2#page=3) · [附录 A](https://arxiv.org/pdf/2107.03374v2#page=19)
