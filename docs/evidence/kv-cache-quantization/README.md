# KV 缓存分组、注意力误差与字节

页面在 efficient-inference.html 的 kv-cache-quantization 小节。可从仓库根目录执行一次标准库复算。

    python3 -B docs/evidence/kv-cache-quantization/check.py

脚本以分数实现每组四个 min–max 刻度，再计算固定 query 的 softmax 和注意力输出。每个分组使用相同的组大小和组数。它核对只改键、只改值以及输出不变的情形，还核对常数 logit 偏移、总变差上界与可取等的两点例。数值演示运行在固定的四行 K、V 矩阵上。

字节例包含打包值、两个 FP16 元数据和 FP16 尾段。它用每元素占用与逐组计数两种方法得到同一结果，范围为单请求单层的 KV 张量。真实显存口径还需计入分页、内存池和工作空间。

论文表格的四个数直接抄自 Llama‑2‑13B 的表 2。脚本核对页面抄录与两种指标的排序。论文数值可对照原表，压缩字节与注意力表格由本站构造。ICML 版 §3.3 的残余区随解码填充与清空，页面字节例采用固定的高精度位置数。[会议正式记录](https://proceedings.mlr.press/v235/liu24bz.html) · [作者 arXiv v2，表 2](https://arxiv.org/html/2402.02750v2#S3.T2) · [§3](https://arxiv.org/html/2402.02750v2#S3)
