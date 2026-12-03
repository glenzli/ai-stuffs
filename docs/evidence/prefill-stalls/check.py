"""Recompute two request timelines for each prefill scheduling policy."""

from itertools import pairwise
from pathlib import Path
import re


PAGE = Path(__file__).resolve().parents[3] / "src/content/inference-engine.html"
PROMPT = 8
DECODE = 4
PREFILL_MS = 1
DECODE_MS = 1


def timeline(chunk):
    pending_prefill, pending_decode = PROMPT, DECODE
    now = 0
    first_token = None
    decode_tokens = [0]  # The old request just emitted a token before the new arrival.
    while pending_prefill or pending_decode:
        if chunk is None and pending_prefill:
            prefill, decode = pending_prefill, 0
        else:
            prefill = min(chunk, pending_prefill) if pending_prefill else 0
            decode = int(pending_decode > 0)
        now += prefill * PREFILL_MS + decode * DECODE_MS
        pending_prefill -= prefill
        pending_decode -= decode
        if prefill and pending_prefill == 0:
            first_token = now
        if decode:
            decode_tokens.append(now)
    gaps = tuple(end - start for start, end in pairwise(decode_tokens))
    return first_token, gaps, now


def main():
    source = PAGE.read_text(encoding="utf-8")
    cases = {"whole": None, "chunk-4": 4, "chunk-2": 2}
    rows = re.findall(
        r'<tr data-prefill-case="([^"]+)"><th scope="row">[^<]+</th>'
        r'<td>(\d+)</td><td>([^<]+)</td><td>(\d+)</td></tr>', source
    )
    assert [name for name, *_ in rows] == list(cases)
    total_time = PROMPT * PREFILL_MS + DECODE * DECODE_MS
    for name, shown_ttft, shown_gaps, shown_max in rows:
        ttft, gaps, end = timeline(cases[name])
        assert len(gaps) == DECODE and sum(gaps) == end == total_time
        assert int(shown_ttft) == ttft and int(shown_max) == max(gaps)
        assert shown_gaps == " / ".join(str(gap) for gap in gaps)
        print(f"{name}: TTFT {ttft} ms; token gaps {shown_gaps} ms")

    feasible = []
    for chunk in range(1, PROMPT + 1):
        ttft, gaps, end = timeline(chunk)
        batches = (PROMPT + chunk - 1) // chunk
        assert ttft == PROMPT * PREFILL_MS + min(DECODE, batches) * DECODE_MS
        assert max(gaps) == chunk * PREFILL_MS + DECODE_MS
        assert end == total_time
        if ttft <= 10 and max(gaps) <= 5:
            feasible.append(chunk)
    assert feasible == [4]
    readouts = dict(re.findall(r'data-prefill-readout="([^"]+)">([^<]+)</strong>', source))
    assert readouts == {
        "makespan": f"{total_time} ms",
        "mean-gap": f"{total_time / DECODE:g} ms",
        "feasible": str(feasible[0]),
    }
    paper = dict(re.findall(r'data-sarathi="([^"]+)">([^<]+)</span>', source))
    assert paper == {
        "hybrid-ttft": "0.53", "hybrid-tbt": "0.68",
        "combined-ttft": "0.76", "combined-tbt": "0.14",
    }
    print("Compared all 8 integer chunk budgets and checked the Sarathi-Serve Table 4 transcription.")


if __name__ == "__main__":
    main()
