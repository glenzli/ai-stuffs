# 开环与闭环压测的排队对照

正文位于 `performance-analysis.html#serving-load`。在仓库根目录复算只需要 Python 标准库。

```sh
python3 scripts/check-serving-load.py
```

`inputs.json` 固定 4 秒发起窗口、20 ms 发起间隔、15 ms 有效服务时间、`[1000, 1250)` 服务暂停和 100 ms 达标期限。脚本逐请求推进一个 FIFO worker 的时间线。开环在整个窗口按日历发出，闭环还等待当前请求完成。发起在窗口内的请求都保留到完成。`results.json` 记录每条请求的发起、开始服务与完成时间，以及三种口径的汇总。

P99 采用最近秩 `ceil(0.99*N)`，期限按请求发起至完成计算，达标吞吐按窗口长度计算。开环 P99 为 255 ms，有 33 条越过期限。闭环 P99 为 15 ms，有 1 条越过期限，实际发起量从 200 降至 188。第三行保留开环请求，故意只计 15 ms 有效服务，展示计时边界怎样漏掉等待。重新计算无停顿对照时，开环和闭环的全部 timestamps 相同。

默认命令核对冻结结果与网页表格。`--record` 只写入不存在的结果文件。参见 [MLPerf Inference Rules §3、§5](https://github.com/mlcommons/inference_policies/blob/42db0915cbce7b185ff9aedc45fd2c22b541169d/inference_rules.adoc) 的服务端到达与计时语义，以及 [wrk2 作者说明](https://github.com/giltene/wrk2#coordinated-omission)。本例固定周期和单 worker，实际 GPU 连续批处理、网络延迟及取消策略需要各自测量。
