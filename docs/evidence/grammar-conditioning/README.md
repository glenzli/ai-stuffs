# 合法完成的条件分布

在仓库根目录运行以下命令。脚本只使用 Python 3 标准库。

```sh
python3 -B docs/evidence/grammar-conditioning/check.py
```

脚本枚举两步概率树和第三步 EOS，用精确分数计算原分布、逐步掩码分布和按合法完成事件得到的完整条件分布。它还沿前缀递归计算成功概率，按下一 token 的条件分布重新枚举，与直接条件化的结果逐一比对。最后核对[页面表格](../../../src/content/decoding-algorithms.html#grammar-conditioning)中的路径、语法状态、每步给定概率、联合概率和总成功概率。

这是有限概率树上的计算演示。条件采样公式对应 Park、Wang、Berg-Kirkpatrick、Polikarpova 和 D'Antoni 在论文 §2 中给出的未来语法合法概率（expected future grammaticality）。 [Grammar-Aligned Decoding · NeurIPS 2024 正式版](https://proceedings.neurips.cc/paper_files/paper/2024/file/2bdc2267c3d7d01523e2e17ac0a754f3-Paper-Conference.pdf) · [arXiv:2405.21047v1 · 2024-05-31](https://arxiv.org/abs/2405.21047v1)
