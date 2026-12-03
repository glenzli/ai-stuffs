"""Replay archived retrieval, a fixed context budget, and literal citation checks."""

from hashlib import sha256
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[3]
REPORT = "artifacts/extension-20261029T022617Z/retrieval/retrieval/report.json"
REPORT_SHA = "c741220f4cf52778aef2f03a264cf3777fa20d4b6de10d349173f05b22bffef0"
QUERY = "resume-keyword"
GOLD = "f938b3d4907afd5f07d9986668ce082113c5e227da7ecf5ea26c3e73cfa681b2"
BUDGET = 1000
SEPARATOR = b"\n\n"
CLAIMS = (("优化器", "调度器"), ("随机数", "数据位置"))


def prefix_context(order, passages):
    included = {}
    payload = bytearray()
    for passage_id in order:
        text = passages[passage_id]
        segment = text.encode("utf-8")
        separator = SEPARATOR if included else b""
        if len(payload) + len(separator) + len(segment) > BUDGET:
            break
        payload.extend(separator)
        payload.extend(segment)
        included[passage_id] = text
    assert bytes(payload) == SEPARATOR.join(text.encode("utf-8") for text in included.values())
    return included, len(payload)


def count_supported(context, cited_id):
    if cited_id not in context:
        return 0
    return sum(all(term in context[cited_id] for term in claim) for claim in CLAIMS)


def main():
    manifest = json.loads((ROOT / "src/experiment-sources.json").read_text(encoding="utf-8"))
    registration = manifest["experiments"]["retrieval"]["report"]
    assert registration["path"] == REPORT and registration["sha256"] == REPORT_SHA
    payload = (ROOT / REPORT).read_bytes()
    assert sha256(payload).hexdigest() == REPORT_SHA
    report = json.loads(payload)
    question = next(query for query in report["queries"] if query["id"] == QUERY)
    assert question["split"] == "validation"
    assert [item["passage_id"] for item in question["gold"]] == [GOLD]
    passages = {record["id"]: record["text"] for record in report["passages"]}
    assert count_supported(passages, GOLD) == len(CLAIMS)
    flat, reranked = (
        [result["passage_id"] for result in question["methods"][name]["results"]]
        for name in ("flat", "rrf-rerank")
    )
    assert len(flat) == len(reranked) == len(set(flat)) == 10
    assert set(flat) == set(reranked)
    cases = {
        "flat-shortlist": (flat[:4], GOLD),
        "flat-full": (flat, GOLD),
        "reranked": (reranked, GOLD),
        "wrong-citation": (reranked, reranked[0]),
    }
    source = (ROOT / "src/content/retrieval-project.html").read_text(encoding="utf-8")
    assert re.search(r"data-rag-packing-budget>([\d,]+)</strong>", source)[1] == f"{BUDGET:,}"
    assert question["query"] in source
    rows = re.findall(
        r'<tr data-rag-chain="([^"]+)"><th scope="row">[^<]+</th>'
        r'<td>([^<]+)</td><td>(\d+)</td><td>(\d+)</td><td>([^<]+)</td><td>(\d+)/2</td></tr>',
        source,
    )
    assert [case for case, *_ in rows] == list(cases)
    for case, rank, count, size, present, supported in rows:
        order, cited_id = cases[case]
        context, used = prefix_context(order, passages)
        evidence_rank = order.index(GOLD) + 1 if GOLD in order else "—"
        assert rank == str(evidence_rank)
        assert int(count) == len(context) and int(size) == used
        assert present == ("是" if GOLD in context else "否")
        assert int(supported) == count_supported(context, cited_id)
        print(f"{case}: evidence rank {rank}, {count} passages / {size} bytes, {supported}/2 supported")


if __name__ == "__main__":
    main()
