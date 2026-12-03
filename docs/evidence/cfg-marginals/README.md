# CFG 的逐时刻分布与采样终点

页面入口为「生成目标与表示（`generation-mechanisms.html#diffusion-guidance`）」中的 CFG 小节。例子取独立的标准正态 C、U，令 X₀=C+U，给定 C=0。布朗加噪的方差增量为 t。引导系数 γ=2，约定 γ=0 和 γ=1 分别返回无条件和直接条件 score。

在仓库根目录执行。

```sh
python3 -B docs/evidence/cfg-marginals/check.py
```

脚本使用 Python 标准库。它按正态精度重算页面三个时刻的两列方差，再从 t=1 的组合分布出发，用四阶 Runge–Kutta 反向积分方差 ODE，核对解析值 9/16。γ=0 和 γ=1 时，两个计算顺序彼此一致，反向积分也回到对应的初始方差。该演算使用固定高斯分布和精确 score。

高斯构造来自 Bradley 和 Nakkiran。这里使用布朗噪声与有限区间，表格和 ODE 数值由本站独立推导。引导系数的记号与 ODE 方程可分别在另外两篇一手论文中核对。

- [Bradley 与 Nakkiran，Classifier-Free Guidance is a Predictor-Corrector，arXiv v2，§3.1](https://arxiv.org/html/2408.09000v2)
- [Ho 与 Salimans，Classifier-Free Diffusion Guidance，arXiv v1，§3](https://arxiv.org/html/2207.12598v1)
- [Song 等，Score-Based Generative Modeling through Stochastic Differential Equations，arXiv v2，§4.3](https://arxiv.org/abs/2011.13456v2)
