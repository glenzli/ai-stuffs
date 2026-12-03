# MoE 路由组与容量溢出

正文位于「架构变体 → 全局负载均衡时，MoE 为什么还会丢 token？」（`architecture-variants.html#moe-routing-capacity`）。在仓库根目录用 Python 3.10 或更新版本运行以下命令。

```sh
python3 docs/evidence/moe-capacity/check.py
```

脚本按固定的 Top-1 指派重算每组专家计数、分组溢出和合用槽位时的溢出，并与正文表格逐格核对。假设每个专家接受其配额范围内的指派，超出则跳过专家计算。把每组容量加总后的结果给出了固定指派下的一个下界。

独立均匀路由算例逐个枚举两个专家、八个 token 的全部 256 种指派，将其平均溢出量和二项分布公式对照。它是显式的概率模型，检验训练数据时需保留真实的组间分配和组内相关性。

输入还记录了 Switch-Base 在三个容量因子下的训练吞吐、10 万步时的负对数困惑度和到达 −1.50 的小时数。脚本逐行核对正文，并复算容量因子 1.0 相比 2.0 的吞吐增幅和过线时间降幅。

- [Switch Transformers，JMLR 2022 §2.2 式 (3) 与表 1](https://www.jmlr.org/papers/volume23/21-0998/21-0998.pdf)
- [GShard v1 §2.2、Algorithm 1](https://arxiv.org/html/2006.16668v1)
- [MegaBlocks v1 §4–5](https://arxiv.org/html/2211.15841v1)
