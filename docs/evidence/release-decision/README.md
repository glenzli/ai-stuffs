# 模型发布判断的成对质量与时延门槛

页面位于评估专题的 release-decision 小节。在仓库根目录执行。

```sh
python3 -B docs/evidence/release-decision/check.py
```

脚本里的质量输入是来源组差值为 −1、0、+1 的固定组数。主指标门槛为 +2 pp，关键切片门槛为 −1 pp。两项预声明的质量比较共用 0.05 的误差预算。每项在独立来源组和有界评分的条件下使用 Hoeffding 区间，联合覆盖由两项误差概率之和给出。真实分析仍需要与目标总体相符的采样和分组。[Hoeffding 1963，定理 2](https://www.cs.rpi.edu/academics/courses/spring06/random/hoefding.pdf#page=5) · [Berger 与 Hsu 1996，§3](https://www.public.asu.edu/~rlberge1/papers/statsci96.pdf#page=6)

教学用时延记录包含 20 个同协议请求。按最近秩读取第 19 个 TTFT，再与 200 ms 的轨迹预算比较。脚本另核对区间端点、预算端点与时延缺失的判定。固定轨迹的经验分位数只说明该批请求的表现。

## 上线后的掉分 / After launch

三份构造记录各含 100 条请求。脚本先按各自的请求比例算正确率，再用上线前 80% 短问答、20% 长文档的比例重算。从 84% 到 72% 的表面落差在固定比例下消失。如果长文档正确率也降到 50%，固定比例得分会降到 82%。同一条验收命令会检查两版页面的表格。

Each constructed record contains 100 requests. The checker computes accuracy with each record's own request mix, then with the pre-release mix of 80% short answers and 20% long-document questions. The apparent drop from 84% to 72% disappears at the fixed mix. If long-document accuracy also falls to 50%, the fixed-mix score drops to 82%. The offline acceptance command checks the table in both editions.

## 归档检索对照

最后读取检索归档的 [Flat 对比 RRF 指定证据命中逐题 JSON](../../../artifacts/evidence-audit-20261029034521Z/retrieval-comparison/retrieval-comparison/paired-test-flat-hit_at_10.json)。核对 SHA-256，再计算问题数、来源组、旧新命中数与差值。此归档是固定测试题的探索性结果，发布验收还需要在候选冻结后的独立评估和同负载资源证据。
