# 同一个模型，答案从哪一步变了？

固定请求为 `模型训练`。两次都用中文小模型归档里 seed 11、第 800 次更新后的 checkpoint 和同一份 tokenizer。第二次在模板末尾追加一个 LF。两次都在单线程 CPU 上以 FP32 运行，不屏蔽词表，贪心生成 48 个 token，均未遇到 EOS。环境、配置、完整首步 logits、输出和原始文件的 SHA-256 均随 [报告](report.json) 保存。这里只检查本地回放的内容差异。

下载 `check.py` 和 `report.json` 放在同一目录，运行 `python3 check.py` 可复算表格。仓库根目录的 `npm run check:offline` 还会校验原始文件、用归档 tokenizer 重算输入并解码输出、对照原始归档的生成记录，以及检查两个语言版本的网页。

已有本地 `.venv-framework` 时，可单独用原始权重重跑两次推理。生成 ID 和文本须逐值相同，首步 logits 逐项绝对误差上限为 `1e-5`。

```sh
python3 -B docs/evidence/serving-replay/check.py --repo . --replay .venv-framework/bin/python
```

## Same model. Where did the answer change?

Both runs use the same request (`模型训练`), tokenizer, and text-model checkpoint from seed 11 after 800 updates. The second template appends one LF. Both runs use one CPU thread, FP32, and unmasked greedy decoding. They reach the 48-token cap without emitting EOS. The [report](report.json) records the environment, model configuration, full first-step logits, generated sequences, and SHA-256 digests for the original files. The result describes a local replay of the output.

Put `check.py` and `report.json` in the same directory, then run `python3 check.py` to recompute the table. From the repository root, `npm run check:offline` also verifies the original files, re-encodes the prompts and decodes the output tokens with the archived tokenizer, compares the reference with the original generation, and checks both language editions.

The command above reruns both prompts with the original weights using the local PyTorch environment. The generated IDs and text must match exactly, and each first-step logit must differ by at most `1e-5`.
