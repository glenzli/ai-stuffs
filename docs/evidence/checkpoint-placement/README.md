# 分段重算的保存峰值

正文位于 `activation-checkpointing.html#checkpoint-placement`。在仓库根目录用 Python 3.10+ 标准库复算。

~~~sh
python3 docs/evidence/checkpoint-placement/check.py
~~~

脚本回放 64 层链的三种分段，核对页面的段长、峰值和补跑调用数。另穷举 1 到 13 层的所有连续分段，在每次保存和释放时更新存活输入集合。它用事件峰值检查固定段数的可行性条件及三角数上限。

本模型仅统计为重算或反向保留的、等大的独立层输入。首个输入计入，段内重算到最后一层的输入为止，反向消费输入之后立即释放。一次反向还会用到权重和上游梯度，这些值与层内工作区、终点输出均另行计量。页面的峰值和调用数是该模型的整数结果。

分段重算与等分内存估算可参见 Chen、Xu、Zhang 与 Guestrin 的 §4.1 算法 1 及 §4.3 式 (1)。文中算法 1 的伪代码会重跑到段末。此处只生成反向接口所需的层输入，并逐段释放边界。[Training Deep Nets with Sublinear Memory Cost，arXiv:1604.06174v2](https://arxiv.org/pdf/1604.06174v2#page=5)
