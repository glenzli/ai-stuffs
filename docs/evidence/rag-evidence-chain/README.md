# 从检索候选到答案引用

页面在 retrieval-project.html 的 rag-evidence-chain 小节。在仓库根目录用 Python 标准库核对归档证据和页面结果。

    python3 -B docs/evidence/rag-evidence-chain/check.py

输入是来源清单登记的中文检索报告，使用 validation 中的 resume-keyword 问题。脚本核对报告 SHA-256，再沿用原跑的 Flat 和候选内 RRF 排名及段落原文。两种前十候选的成员相同。拼装固定为 1,000 个 UTF‑8 字节，按顺序保留完整段落，段间用两个换行；下一段超出预算就停止。

两组预先标记的事实为「优化器、调度器」和「随机数、数据位置」。答案及引用是固定对照。脚本检查引用的段落是否送入上下文，并检查该段是否包含一组事实的两个标记。校验只覆盖这道题和这些标记。RAGChecker 的论文另有通用的逐陈述诊断和实测对照。[RAGChecker v1，§3.3 与表 3](https://arxiv.org/html/2408.08067v1)
