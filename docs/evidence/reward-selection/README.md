# 代理判分与入选结果的独立复核

正文位于 `model-evaluation.html#reward-overoptimization`。在仓库根目录运行：

```sh
python3 scripts/check-reward-selection.py
```

`inputs.json` 保存 120 道留出图与三份底座策略的完整 360 行概率投影。每行记录 seed、题号、按完整规则成功的单次概率与只到达终点的单次概率。三份策略使用相同题集，因此这里平均的是 360 个题目与策略组合。

概率来自 `rl-critical-decisions` 工件对每道题 64 条完整路线的穷举。投影保留 `arms.base.valid_mass` 与 `arms.base.endpoint_mass`，原始 JSONL 的长度、SHA-256、路径与行数随投影登记。完整工件可用时进一步核对来源与全量投影：

```sh
python3 scripts/check-reward-selection.py --source \
  artifacts/rl-critical-decisions-20261201/rl-critical-decisions/probabilities.jsonl
```

`--source` 按字节核验原始文件，再逐行比较保存的两个概率。默认用随仓库提交的投影独立复算。原实验归档中的 `source/scripts/rl-critical-decisions-lab.py --verify rl-critical-decisions` 可以从冻结策略与留出图重新穷举。

对每题独立有放回采样，候选预算取 1、2、4、8、16、32。代理选择器取最早到达终点的路线，候选全失败时取第一条。完整通过必然到达终点。完整规则这一列是同分布下至少一个完全正确候选的概率。脚本用闭式与逐次等待两种算法复算每行，并核对页面显示值与横条数值。

第二个例子使用人工固定的三档分数和正确数，隔离最高分档误判的影响。脚本用分数分桶的最大值分布计算，并对 1 至 4 次采样穷举核对。这个例子和路线概率复算各自有明确输入与选择规则。改变采样相关性、重训策略或替换判分器都需要单独测量。

研究背景见 [Gao、Schulman 与 Hilton，ICML 2023](https://proceedings.mlr.press/v202/gao23h.html)。原论文用独立的金标准奖励模型比较 RL 和 best-of-N，本地路线实验用可穷举的完整任务规则复核代理选择结果。
