# 数据来源配比与训练 loss

页面在 training-failures.html 的 loss-mixture-shift 小节。可从仓库根目录用 Python 标准库复算。

    python3 -B docs/evidence/loss-mixture/check.py

固定输入是两个窗口、两个来源的有效 token 数和 NLL 求和。用逐来源 token 加权及直接汇总两种算法核对原始平均值。然后先按前窗配比换均值，再换成后窗配比，精确验证两个变化项之和。

这是用于诊断口径的构造算例。论文资料是独立出处，报告真实训练配比与逐域验证指标。可核对 NeurIPS 正式版表 1 的 Pile-CC 权重与图 4 的 8B 结果。[Xie 等，DoReMi 表 1](https://proceedings.neurips.cc/paper_files/paper/2023/file/dcba6be91359358c2355cd920da3fcbd-Paper-Conference.pdf#page=6) · [图 4](https://proceedings.neurips.cc/paper_files/paper/2023/file/dcba6be91359358c2355cd920da3fcbd-Paper-Conference.pdf#page=5)
