# DistServe 表 2 的达标率复算

正文位于 `performance-analysis.html#distserve-attainment`。从仓库根目录用 Python 标准库运行。

```sh
python3 scripts/check-distserve-slo.py
```

`inputs.json` 转录 [DistServe，OSDI 2024，§6.4 表 2](https://www.usenix.org/system/files/osdi24-zhong-yinmin.pdf#page=13) 的七个名义到达率点，包括 vLLM 和 DistServe-Low 的试验台实测及模拟比例。脚本用 `Decimal` 检查正文表格和数值，分别计算名义到达率乘实测达标比例、给定 90% 门槛的最高已测点、以及模拟相对实测的绝对和相对偏差。绝对偏差用百分点，相对偏差以对应实测比例为分母。

在名义 2 请求/秒一行，实测 52.8% 和 99.3% 分别换算为 1.0560 和 1.9860 个达标请求/秒。此乘积基于论文给定的名义率。作者在 §2 中的 per-GPU goodput 另含达标门槛与 GPU 归一。联合达标下界的十请求反例使用另行指定的固定集合，与作者的原始请求样本无关。
