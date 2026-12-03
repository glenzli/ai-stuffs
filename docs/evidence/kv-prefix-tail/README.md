# Prefix cache 的尾段重算

正文位于 `inference-engine.html#kv-prefix-tail`。运行命令使用 Python 标准库。

```sh
python3 -B docs/evidence/kv-prefix-tail/check.py
```

脚本从网页读取四行固定输入和预期值，以逐块、逐 Q–K 对枚举检查表格，再遍历 1–32 个 prompt token、六种块大小及每种大小可能具有的连续完整命中数。固定 L=16、B=4、H=4 时跳过 12 个位置，还有 58 个逻辑可见的 Q–K 对；把 L 增至 17 且保留同样的四个命中块，余下 17 对。

版本依据是 vLLM 0.10.2。V1 的 `get_computed_blocks` 对普通请求以 `request.num_tokens - 1` 限制可复用长度。`FullAttentionManager.find_longest_cache_hit` 按整块数截断，遇到第一个缺块即停止。复算针对首次生成、单组全注意力、单 context-parallel rank、标准解码和启用前缀缓存的输入。请求 prompt logprobs 时该版本跳过前缀缓存查找。EAGLE 路径还有单独的删块逻辑。[缓存管理器源码](https://docs.vllm.ai/en/v0.10.2/api/vllm/v1/core/kv_cache_manager.html#vllm.v1.core.kv_cache_manager.KVCacheManager.get_computed_blocks) · [全注意力管理器源码](https://docs.vllm.ai/en/v0.10.2/api/vllm/v1/core/single_type_kv_cache_manager.html#vllm.v1.core.single_type_kv_cache_manager.FullAttentionManager.find_longest_cache_hit)

计数单位是每层每个 query head 的逻辑可见 Q–K 对。运行时耗时由真实请求调度、所用 kernel 和其他模型层共同决定。
