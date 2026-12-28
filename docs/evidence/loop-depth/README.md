# 深度循环账本 / Recurrent depth audit

在仓库根目录用 Python 3.10 或更新版本运行。两个参数可分别核对原始页面和构建后的英文页。

~~~sh
python3 -B docs/evidence/loop-depth/check.py --page src/content/architecture-variants.html
python3 -B docs/evidence/loop-depth/check.py --page dist/en/architecture-variants.html
~~~

独立使用时把 [check.py](check.py) 和 [inputs.json](inputs.json) 放在一起，运行
**python3 -B check.py** 即可。摘录记录上游配置文件的固定提交、字段与 SHA-256。
若已保存两份原始配置，可用 **--upstream GLM_CONFIG DORY_CONFIG** 校验文件哈希和摘录一致性。

GLM 的账本按文本主干中的 KV 位置计数。Dory 按单请求、8,192 token、未分片 BF16
计算注意力 KV 的逻辑字节，并另列 GDP 状态份数。混合深度只核算 8K 预训练的两阶段。
评分与 GPU 数据来自页面所列作者报告。

## English

Run the commands above from the repository root with Python 3.10 or later.
Each command checks the calculations against the named HTML source or build.
Keep [check.py](check.py) beside [inputs.json](inputs.json) to run the audit offline with
**python3 -B check.py**. If you have both original configs, pass
**--upstream GLM_CONFIG DORY_CONFIG** to verify their SHA-256 hashes and the excerpted fields.

The GLM example counts cached token positions in the text decoder. The Dory example
counts logical BF16 attention KV bytes for one unsharded 8,192-token request and
lists the number of GDP states separately. The mixed-depth calculation covers the two
8K pretraining phases. Benchmark scores and GPU measurements come from the linked author reports.
