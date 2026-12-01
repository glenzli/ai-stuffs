# Deletion Tuning 的同置零数对照

正文位于 `posttraining.html#deletion-tuning`。在仓库根目录用已安装 `scripts/framework-requirements.txt` 的环境运行：

```sh
.venv-framework/bin/python -B scripts/check-deletion-tuning.py
```

脚本从 `inputs.json` 生成五组 CPU float64 的 SwiGLU 参数与样本，分别使用固定的参数、拟合、留出、教师掩码、分数初始化和随机对照种子。`results.json` 保存环境、配置哈希、各组最终置零位置、每个随机掩码的读数、有限差分误差与张量字节数。默认复算并核对页面表格；`--record` 只允许写入尚不存在的结果文件。

## 对照口径

- 无偏置 SwiGLU 层的 gate 为 12×8。底座、up 和 down 权重始终固定。每组教师在 gate 随机置零 8 个值，用拟合输入产生连续回归标签，另用独立输入产生留出标签。优化器无法访问教师掩码与留出标签。
- 学习分支通过 sigmoid 掩码拟合，使用低 Wanda 分数位置初始化负 logit，按固定步数提高 sigmoid 的陡峭度。最终阈值为 `logit > 0`，删除个数由训练决定。Wanda 对照按整个 gate 矩阵的固定分数排序，随机对照抽取 32 个同基数掩码。两组都按对应种子的学习分支置零数配额。
- `task_mse` 比较留出输出与教师，`output_drift_mse` 比较同一批留出输入下的输出与原底座。随机分支先在种子内取均值，再给每个种子等权。两种 MSE 都按所有输出坐标平均。
- 实测字节使用张量元素数乘元素宽度，原始掩码使用 NumPy `packbits`，无容器或压缩元数据。代码复核解包与硬掩码输出一致；零输入上的非零目标是这一无偏置层的表达范围对照。

[论文 v1 §4、§5.3](https://arxiv.org/html/2611.10866v1) 给出软/硬掩码、Wanda 初始化和原作者的单次剪枝消融。[作者仓库](https://github.com/agentic-learning-ai-lab/deleting-weights#released-masks) 公开部分模型掩码和评估命令。本站的固定回归任务检验机制和部署表示，原论文的大模型任务、峰值显存、吞吐和遗忘率需要各自的模型与实验配置。
