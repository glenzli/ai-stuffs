# 五个模型结构算例 · Five worked examples

[中文](#中文) · [English](#english)

## 中文

在仓库根目录运行以下命令。需要 Python 3.10+ 标准库。也可以只下载 `check.py` 和 `inputs.json`，放到同一目录后运行 `python3 -B check.py`。

```sh
python3 -B docs/evidence/2026-12-structures/check.py
npm run check:offline
```

第一条命令复算固定输入。第二条还会构建整站，核对两种语言页面的 28 个标记读数，以及两份下载文件。已有构建时，可在第一条命令末尾加 `--dist dist` 直接核对两版页面。

| 算例 | 怎样复算 | 一手来源 |
| --- | --- | --- |
| MFlashKV | 从公开的共享 KV 形状算出每块的字节数。用两条合成 SSD 队列复算最后完成时刻和超出取块窗口的等待。 | [MFlashKV v1，§5、§8.1–8.2 与表 3](https://arxiv.org/html/2612.09588v1) |
| Native Sparse DeltaNet | 用有理数比较分开更新三页与下三角求解。让第二次写入改用正交方向，再核查重叠页是否影响预测。用公开尺寸计算 BF16 与 FP32 页大小。 | [NSD v1，式 3–6、12、表 3 和附录 D.2](https://arxiv.org/html/2612.30355v1) |
| Reversal Blocking | 重算作者给出的两道模 23 例题和八选一机会基准。在教学执行器里检查一轮、十轮和提前写回，观察哪个执行顺序能把中间值传给第二步。 | [Reversal Blocking v1，图 2、§3–5 与附录 A.6](https://arxiv.org/html/2612.38583v1) · [公开代码和任务资料](https://github.com/smart-pigsy/reversal-blocking-cot) |
| Qwen4 | 用公开的拼接宽度和 BF16 精度复算每个位置的逻辑读取字节数。用首发说明里的近似参数量估算表的权重容量。 | [Qwen4-35B-A3B 配置](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json) · [配置版本 a356675](https://huggingface.co/Qwen/Qwen4-35B-A3B/commit/a35667515bad69354d760993f9bb9630622bfc6d) · [首发说明](https://huggingface.co/blog/qwen4) |
| Molmo 3 | 用人工给定的三级分数重算四个位置的 logit 和二值掩码。 | [Ai2 技术报告，§3.2 与图 4](https://allenai.org/papers/molmo3#page=7) · [发布记录](https://allenai.org/blog/molmo3) |

`inputs.json` 中的 `reported` 保存论文的汇总读数和条件，供对照原文与两版页面。训练、服务压测和模型评估的条件以相应论文为准。离线脚本执行页面上的固定算例。

## English

Run the commands below from the repository root. The checker uses the Python 3.10+ standard library. To run the example bundle by itself, put `check.py` and `inputs.json` in the same directory and run `python3 -B check.py`.

```sh
python3 -B docs/evidence/2026-12-structures/check.py
npm run check:offline
```

The first command recalculates the fixed examples. The second builds the site and checks the 28 marked readouts in both editions and both downloadable files. If the site is already built, add `--dist dist` to the first command to check both editions.

| Example | What the check does | Primary source |
| --- | --- | --- |
| MFlashKV | Computes the block size from the published shared-KV layout. Uses two synthetic SSD queues to find the last completion time and any wait beyond the fetch window. | [MFlashKV v1, §§5 and 8.1–8.2, Table 3](https://arxiv.org/html/2612.09588v1) |
| Native Sparse DeltaNet | Uses exact fractions to compare page updates with a triangular solve. Checks whether orthogonal writes share a page without interference. Computes BF16 and FP32 page sizes from the published shape. | [NSD v1, Eqs. 3–6 and 12, Table 3, Appendix D.2](https://arxiv.org/html/2612.30355v1) |
| Reversal Blocking | Recalculates the authors’ two modulo-23 examples and the eight-way chance baseline. Runs a small executor for one pass, ten passes, and early writeback to see when the second operation gets its input. | [Reversal Blocking v1, Figure 2, §§3–5, Appendix A.6](https://arxiv.org/html/2612.38583v1) · [Code and task materials](https://github.com/smart-pigsy/reversal-blocking-cot) |
| Qwen4 | Uses the published width and BF16 precision to calculate logical bytes per position. Estimates table storage from the rounded parameter count in the launch notes. | [Qwen4-35B-A3B configuration](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json) · [Configuration revision a356675](https://huggingface.co/Qwen/Qwen4-35B-A3B/commit/a35667515bad69354d760993f9bb9630622bfc6d) · [Launch notes](https://huggingface.co/blog/qwen4) |
| Molmo 3 | Adds the three levels of synthetic scores and calculates the logits and binary mask for four locations. | [Ai2 report, §3.2 and Figure 4](https://allenai.org/papers/molmo3#page=7) · [Release notes](https://allenai.org/blog/molmo3) |

The `reported` entries in `inputs.json` preserve aggregate results and conditions for comparison with the papers and both editions. The papers describe the original training, serving, and evaluation runs. The offline checker runs the fixed examples.
