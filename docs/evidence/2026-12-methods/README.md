# 五个研究算例 · Five worked research examples

在仓库根目录运行 `python3 -B docs/evidence/2026-12-methods/check.py`。若已构建站点，追加 `--dist dist` 可核对五个章节中英页面的全部 15 个读数。也可下载脚本和 `inputs.json` 到同一目录，离线运行 `python3 check.py`。

Run `python3 -B docs/evidence/2026-12-methods/check.py` from the repository root. Add `--dist dist` after a build to verify all 15 displayed values in both editions. For offline use, save the script and `inputs.json` in the same directory and run `python3 check.py`.

| 来源 / Source | 核验 / Check |
| --- | --- |
| [TRIP v1](https://arxiv.org/html/2612.05253v1) | 附录 A.4 的语料效率比、人工设定的笔记奖励与 RLOO 优势 / Equivalent corpus-size ratio from Appendix A.4 and RLOO advantages for synthetic rewards |
| [FLUNG v1](https://arxiv.org/html/2612.06003v1) | 两个词向量的期望、速度与一步 Euler / Two-token posterior mean, velocity, and one Euler step |
| [Ai2 Olmo 预览 / preview](https://allenai.org/blog/google-cloud-neurips) | 用简化分数展示替换后缀为何能改变全篇选池 / A toy example of how changing the suffix can change a document-level expert pool |
| [LoD Attention v1](https://arxiv.org/html/2612.06330v1) | 四位置的密集与摘要 softmax、表 4 的缓存节省 / Exact and summarized attention over four positions, and cache savings from Table 4 |
| [Decision Assistants v1](https://arxiv.org/html/2612.37771v1) | 同一真实选项下两组人工概率的得分 / Scores for two toy probability distributions on the same outcome |

纸面读数来自论文显示值，脚本只复算其算术。其余输入均为合成，不用模型权重，不重跑论文训练、推理测速或评估。

Calculations from papers use the published rounded values. All other inputs are synthetic. The script runs without model weights and does not rerun training, latency benchmarks, or evaluations.
