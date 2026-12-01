"""Compare fixed arrivals and response-paced arrivals for the same paused FIFO server."""

import argparse
import hashlib
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs/evidence/serving-load"
PAGE = ROOT / "src/content/performance-analysis.html"
VIEWS = ("open", "closed", "service-only")


def serve(arrival, previous_finish, work, pause):
    start = max(arrival, previous_finish)
    if pause is None:
        return [arrival, start, start + work]
    pause_start, pause_end = pause
    if pause_start <= start < pause_end:
        start = pause_end
    finish = start + work
    if start < pause_start < finish:
        finish += pause_end - pause_start
    return [arrival, start, finish]


def schedule(spec, *, wait_for_reply):
    interval = spec["issue_interval_ms"]
    arrival = finish = 0
    requests = []
    while arrival < spec["observation_ms"]:
        row = serve(arrival, finish, spec["active_service_ms"], spec["service_pause_ms"])
        requests.append(row)
        finish = row[-1]
        arrival += interval
        if wait_for_reply:
            arrival = max(arrival, finish)
    return requests


def stats(spec, latencies):
    samples = sorted(latencies)
    n = len(samples)
    on_time = sum(delay <= spec["deadline_ms"] for delay in samples)
    seconds = spec["observation_ms"] / 1000
    return {"issued": n, "offered_qps": n / seconds,
            "p50_ms": samples[(50 * n + 99) // 100 - 1], "p99_ms": samples[(99 * n + 99) // 100 - 1],
            "max_ms": samples[-1], "missed_deadline": n - on_time, "goodput_qps": on_time / seconds}


def check_service(trace, spec):
    previous_finish = 0
    down_start, down_end = spec["service_pause_ms"]
    for arrival, start, finish in trace:
        assert start >= max(arrival, previous_finish)
        unavailable = max(0, min(finish, down_end) - max(start, down_start))
        assert finish - start - unavailable == spec["active_service_ms"]
        previous_finish = finish


def run(spec):
    open_loop = schedule(spec, wait_for_reply=False)
    closed = schedule(spec, wait_for_reply=True)
    steady = {**spec, "service_pause_ms": None}
    assert schedule(steady, wait_for_reply=False) == schedule(steady, wait_for_reply=True)
    assert [row[0] for row in open_loop] == list(range(0, spec["observation_ms"], spec["issue_interval_ms"]))
    assert all(next_row[0] >= row[-1] for row, next_row in zip(closed, closed[1:]))
    assert len(open_loop) > len(closed)
    for trace in (open_loop, closed):
        check_service(trace, spec)
    assert serve(995, 0, 15, spec["service_pause_ms"]) == [995, 995, 1260]

    views = {"open": stats(spec, [finish - arrival for arrival, _, finish in open_loop]),
             "closed": stats(spec, [finish - arrival for arrival, _, finish in closed]),
             "service-only": stats(spec, [spec["active_service_ms"]] * len(open_loop))}
    assert views["open"]["p99_ms"] > views["closed"]["p99_ms"]
    assert views["open"]["missed_deadline"] > views["closed"]["missed_deadline"] > 0
    assert views["service-only"]["missed_deadline"] == 0
    return {"input_sha256": hashlib.sha256((EVIDENCE / "inputs.json").read_bytes()).hexdigest(),
            "time_columns": ["arrival", "service_start", "completion"],
            "open_requests": open_loop, "closed_requests": closed, "views": views}


def verify_page(result):
    rows = re.findall(r'<tr data-serving-load="([a-z-]+)">(.*?)</tr>', PAGE.read_text(), re.S)
    assert [view for view, _ in rows] == list(VIEWS)
    for name, html in rows:
        data = result["views"][name]
        expected = [str(data[k]) for k in ("issued", "p50_ms", "p99_ms", "missed_deadline")]
        expected.append(f'{data["goodput_qps"]:.2f}')
        assert re.findall(r"<td>([^<]+)</td>", html) == expected, (name, expected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    result = run(json.loads((EVIDENCE / "inputs.json").read_text()))
    path = EVIDENCE / "results.json"
    if args.record:
        with path.open("x") as out:
            json.dump(result, out, indent=2)
            out.write("\n")
    else:
        assert result == json.loads(path.read_text())
        verify_page(result)
    print(json.dumps(result["views"], ensure_ascii=False))
