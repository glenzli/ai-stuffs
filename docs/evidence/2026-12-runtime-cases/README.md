# 时间线与文本生成 · Schedules and text generation

[中文](#中文) · [English](#english)

## 中文

把 `check.py` 和 `inputs.json` 放到同一目录，运行 `python3 -B check.py`。需要 Python 3.10+ 标准库。输入文件保存教学设置、论文汇总读数，以及归档中文模型的完整合并规则和首步 logits。

```sh
python3 -B docs/evidence/2026-12-runtime-cases/check.py --repo . --dist dist
npm run check:offline
```

已有站点构建时，第一条命令可直接校对原始工件和中英文页面。整站命令还会检查下载文件与仓库内的证据是否一致。

| 算例 | 复算内容 | 一手依据 |
| --- | --- | --- |
| PanPipe | 枚举前向与反向块的配对，求时隙上界。用有效 token 个数核对整条序列的平均损失。 | [PanPipe v1，§3.2–3.5、§4.1 与表 1](https://arxiv.org/html/2612.40826v1) |
| 异步 RL | 逐组生成起始、完成、取走的记录，从日志算版本差，再与稳态公式对照。按固定节点总数重算两个子系统的瓶颈。 | [Asynchronous RL Done Right v1，§3.1–3.2、§4.1 与表 2](https://arxiv.org/html/2612.39594v1) |
| Context Bookmarking | 用固定引用恢复 18:00 的记录，与后来实时查询的读数对照。 | [Recoverable Context Compression v1，§3–4 与表 2](https://arxiv.org/html/2612.12493v1) |
| Basil 1B | 数一次前向的层块调用，并按训练时的均匀分布算平均执行深度。 | [Basil 1B v1，表 1、§3 与 §8.4](https://arxiv.org/html/2612.37545v1) · [作者的权重与训练工件](https://huggingface.co/collections/Rhine-AI/basil) |
| 文本到首个字符 | 从 UTF-8 编码开始跑完整的归档 BPE 合并表，再用整词表分数计算贪心选择及其概率。逐个还原选中 ID 的字节，检查第一批可打印字符何时完整。 | [归档生成回放](../serving-replay/README.md) |
| 流式停止 | 对前三个归档输出 ID 应用两条停止规则，逐步核对解出的字、待定文字和实际发出的片段。 | [归档生成回放](../serving-replay/README.md) · [停止算例](../../../src/content/decoding-algorithms.html#streaming-stop) |
| 长度上限与收尾 | 分别重放到 1 个和 2 个输出 token。核对末尾未拼成字的字节、停止过滤器里的文字和客户端最终收到的内容。 | [收尾算例](../../../src/content/decoding-algorithms.html#stream-finish) · [AIPerf 的 TTFT 口径](https://docs.nvidia.com/aiperf/reference/ai-perf-metrics-reference#time-to-first-token-ttft) |
| 追加文字与缓存前缀 | 用同一份归档合并表重算三个输入，加入 BOS，再逐个比较相邻两条的共同 ID 前缀。 | [归档分词与复用示例](../../../src/content/data-tokenizer.html) |
| 反转题标签与一次分数改动 | 构造带 EOS 的监督标签。另用独立的教学输入重算示意嵌入表的形状，以及只抬高正确项分数时的交叉熵变化。 | [反转实验代码](../../../scripts/learning_core.py)与固定教学输入 |
| 扩词表与交叉熵 | 保持原有 logits 和正确标签，添加一个输出候选，重算正确项的概率及损失。 | [扩词表算例](../../../src/content/training.html#vocabulary-loss)和固定教学输入 |
| 新增输出行的初始化 | 固定归档的首步 logits。按零行、旧行精确均值及最高分行算出新候选的分数、概率和均值上界。 | [归档生成回放](../serving-replay/README.md) · [Hewitt 的推导](https://www.cs.columbia.edu/~johnhew/vocab-expansion.html) |
| 每 token 与每字节损失 | 对相同原文核对归档切分与逐字节切分的 token 数，用指定概率重算总损失和每字节损失。 | [每字节损失算例](../../../src/content/model-evaluation.html#byte-normalized-loss)和固定教学输入 |

`--repo .` 会校验归档 tokenizer 和首步回放报告的文件身份，并逐项对照输入中的冻结数据。论文表格保留为作者汇总读数。训练与吞吐条件列在正文和输入文件内。

## English

Put `check.py` and `inputs.json` in the same directory and run `python3 -B check.py`. The checker uses the Python 3.10+ standard library. The inputs contain the teaching cases, reported paper results, the archived Chinese model’s complete merge list, and its first-step logits.

```sh
python3 -B docs/evidence/2026-12-runtime-cases/check.py --repo . --dist dist
npm run check:offline
```

If the site is already built, use the first command to check the original artifacts and readouts in both editions. The site-wide command also checks that the downloads match the evidence in the repository.

| Example | What to recalculate | Primary source |
| --- | --- | --- |
| PanPipe | Enumerate the forward and backward chunk pairs to find the slot bound. Check the sequence loss against the counts of valid tokens. | [PanPipe v1, §§3.2–3.5 and 4.1, Table 1](https://arxiv.org/html/2612.40826v1) |
| Asynchronous RL | Record when each group starts, finishes, and leaves the queue. Compare its version gap with the steady-state formula, then calculate the bottleneck for each node split. | [Asynchronous RL Done Right v1, §§3.1–3.2 and 4.1, Table 2](https://arxiv.org/html/2612.39594v1) |
| Context Bookmarking | Load the 18:00 observation by its reference and compare it with the later live reading. | [Recoverable Context Compression v1, §§3–4, Table 2](https://arxiv.org/html/2612.12493v1) |
| Basil 1B | Count the blocks executed per forward pass and the mean depth under the uniform training schedule. | [Basil 1B v1, Table 1, §§3 and 8.4](https://arxiv.org/html/2612.37545v1) · [Weights and training artifacts](https://huggingface.co/collections/Rhine-AI/basil) |
| From text to the first character | Encode UTF-8 using the full archived BPE merge list, then recover the greedy choice and its probability from the vocabulary scores. Decode the selected IDs incrementally to see when each character becomes displayable. | [Archived generation replay](../serving-replay/README.md) |
| Stop strings in a stream | Apply two stop rules to the first three archived output IDs. Check what each step decodes, holds back, and sends. | [Archived generation replay](../serving-replay/README.md) · [Stop-string example](../../../src/content/decoding-algorithms.html#streaming-stop) |
| Finishing at the token cap | Replay with caps of one and two output tokens. Check the incomplete bytes, the stop filter's buffer, and the text the client receives. | [Stream finishing example](../../../src/content/decoding-algorithms.html#stream-finish) · [AIPerf's TTFT definition](https://docs.nvidia.com/aiperf/reference/ai-perf-metrics-reference#time-to-first-token-ttft) |
| Appended text and cache prefixes | Encode three prompts with the archived merge list, add BOS, and compare the common token prefix of each consecutive pair. | [Tokenization and cache example](../../../src/content/data-tokenizer.html) |
| Reversal labels and a score perturbation | Align next-token labels including EOS. Separate teaching inputs give the illustrated embedding shape and the cross-entropy change when only the correct score increases. | [Reversal experiment source](../../../scripts/learning_core.py) and fixed teaching inputs |
| Vocabulary growth and cross-entropy | Keep the existing logits and target, add one output candidate, and recalculate the target probability and loss. | [Vocabulary growth example](../../../src/content/training.html#vocabulary-loss) and fixed teaching inputs |
| Initializing a new output row | Hold the archived first-step logits fixed. Recover the new score and probability for a zero row, the exact mean row, and a copy of the top-scoring row, along with the bound for the exact mean. | [Archived generation replay](../serving-replay/README.md) · [Hewitt's derivation](https://www.cs.columbia.edu/~johnhew/vocab-expansion.html) |
| Loss per token and per byte | Count tokens under the archived tokenizer and a byte tokenizer for the same text. Use the given probabilities to calculate the total loss and the loss per byte. | [Bits-per-byte example](../../../src/content/model-evaluation.html#byte-normalized-loss) and fixed teaching inputs |

`--repo .` verifies the identities of the archived tokenizer and replay report and compares them with the frozen inputs. The published tables are author-reported results. The chapters and input file specify the training and throughput conditions.
