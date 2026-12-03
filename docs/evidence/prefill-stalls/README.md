# 分块 prefill 与出字停顿

页面在 inference-engine.html 的 prefill-stalls 小节。可从仓库根目录用 Python 标准库复算。

    python3 -B docs/evidence/prefill-stalls/check.py

脚本模拟一条正在出字的旧请求与一条新到的长请求，逐轮累加两种工作的时间。它核对三种调度的首 token 时刻和四个出字间隔，逐个枚举八种整数块长，并与两条闭式公式核对。假设固定计算时间、轮末交付、无额外排队和公共开销。这里只有两条请求，表格的最大间隔对应旧请求自己的时间线。

页内另抄录 Sarathi-Serve 表 4 的 OpenChat ShareGPT4 对照列。脚本核对这四项抄录，作者实验的模型、设备、指标分位数和预算由论文给出。[Agrawal 等，OSDI 2024，表 4 与 §5.4.2](https://www.usenix.org/system/files/osdi24-agrawal.pdf#page=14)
