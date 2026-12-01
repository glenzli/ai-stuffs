# DPO 的似然位移与同 margin 对照

正文位于 `posttraining-deep.html#dpo-likelihood`。在仓库根目录运行 Python 标准库脚本。

```sh
python3 scripts/check-dpo-displacement.py
```

三个结果分别为 chosen、rejected 和第三个结果。策略和参考均以零 logits 开始。共享参数分支以 logits `(θ, 0, 3θ)` 做一次梯度下降。独立参数分支对两个偏好 logit 直接求梯度，使用较小步长使两分支获得相同的 margin。脚本重算完整 softmax 和 DPO loss，并用中心有限差分核对共享参数的 loss 与 chosen log-prob 导数。

固定的一对和欧氏梯度方向下，chosen 的瞬时变化由它自己的 log-prob 梯度与两梯度之差的内积决定。本站的三结果例与匹配 margin 对照用来检验这个机制。长期训练、序列输出、批内梯度和真实模型的响应质量需要相应证据。

一手来源为 [Rafailov 等，DPO v3](https://arxiv.org/abs/2305.18290v3) 与 [Razin 等，ICLR 2025，v4 §3–4](https://arxiv.org/html/2410.08847v4)。
