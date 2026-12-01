"""Check split contamination candidates against exhaustive shingle overlap."""

import argparse
from collections import defaultdict
from fractions import Fraction
import hashlib
from itertools import combinations
import json
from pathlib import Path
import re
from unicodedata import normalize


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs/evidence/split-overlap"
PAGE = ROOT / "src/content/model-evaluation.html"
VIEWS = ("exact", "strict", "loose", "exhaustive")


def words(text):
    return re.findall(r"[a-z0-9]+", normalize("NFKC", text).casefold())


def signature(shingles, width, seed):
    return [min(hashlib.sha256(f"{seed}/{draw}/{a}/{b}".encode()).digest() for a, b in shingles)
            for draw in range(width)]


def candidates(signatures, bands, rows):
    buckets = defaultdict(list)
    for name, values in signatures.items():
        assert len(values) == bands * rows
        for band in range(bands):
            buckets[band, tuple(values[band * rows:(band + 1) * rows])].append(name)
    return {pair for bucket in buckets.values() for pair in combinations(sorted(bucket), 2)}


def groups(names, edges):
    neighbors = {name: set() for name in names}
    for a, b in edges:
        neighbors[a].add(b)
        neighbors[b].add(a)
    remaining = set(names)
    components = []
    while remaining:
        first = min(remaining)
        remaining.remove(first)
        component = [first]
        for name in component:
            additions = sorted(neighbors[name] & remaining)
            component.extend(additions)
            remaining.difference_update(additions)
        components.append(sorted(component))
    return components


def summary(pairs, reference):
    return {"candidate_count": len(pairs), "verified": len(pairs & reference),
            "missed": sorted(reference - pairs), "below_threshold": sorted(pairs - reference)}


def run(spec):
    contents = {row["id"]: words(row["text"]) for row in spec["documents"]}
    split = {row["id"]: row["split"] for row in spec["documents"]}
    assert len(contents) == len(spec["documents"]) and all(len(tokens) > 1 for tokens in contents.values())
    assert set(split.values()) == {"train", "eval"}
    names = sorted(contents)
    hashes = {name: hashlib.sha256(" ".join(contents[name]).encode()).hexdigest() for name in names}
    shingles = {name: set(zip(contents[name], contents[name][1:])) for name in names}
    signatures = {name: signature(shingles[name], spec["minhash_width"], spec["seed"]) for name in names}
    threshold = Fraction(spec["threshold"])

    overlaps, cross = {}, set()
    containment = []
    for a, b in combinations(names, 2):
        shared = len(shingles[a] & shingles[b])
        overlaps[a, b] = Fraction(shared, len(shingles[a] | shingles[b]))
        if split[a] != split[b]:
            cross.add((a, b))
            evaluation, training = (a, b) if split[a] == "eval" else (b, a)
            exact_containment = Fraction(shared, len(shingles[evaluation]))
            if exact_containment == 1 and overlaps[a, b] < threshold:
                containment.append({"evaluation": evaluation, "train": training, "jaccard": str(overlaps[a, b]),
                                    "evaluation_containment": str(exact_containment)})

    qualified = {pair for pair, score in overlaps.items() if score >= threshold}
    reference = cross & qualified
    exact = {pair for pair in cross if hashes[pair[0]] == hashes[pair[1]]}
    strict = cross & candidates(signatures, *spec["bandings"]["strict"])
    loose = cross & candidates(signatures, *spec["bandings"]["loose"])
    assert strict <= loose  # Each 8-row band is split into four 2-row bands.
    views = {label: summary(pairs, reference) for label, pairs in zip(VIEWS, (exact, strict, loose, cross), strict=True)}

    components = groups(names, qualified)
    crossing = [component for component in components if len({split[name] for name in component}) > 1]
    assert overlaps["resume-a", "resume-b"] == overlaps["resume-b", "resume-c"] == Fraction(2, 3)
    assert overlaps["resume-a", "resume-c"] == Fraction(3, 7)
    assert ["resume-a", "resume-b", "resume-c", "resume-copy"] in crossing
    assert all(set(a).isdisjoint(b) for a, b in combinations(components, 2))
    group_id = {name: i for i, component in enumerate(components) for name in component}
    assert all(group_id[a] == group_id[b] for a, b in qualified)
    assert containment and views["strict"]["missed"] and views["loose"]["below_threshold"]
    return {"input_sha256": hashlib.sha256((EVIDENCE / "inputs.json").read_bytes()).hexdigest(),
            "normalized_hashes": hashes, "pair_scores": [{"pair": pair, "jaccard": str(score)} for pair, score in overlaps.items()],
            "cross_split_qualified": sorted(reference), "views": views, "components": components,
            "crossing_components": crossing, "below_threshold_containment": containment}


def verify_page(result):
    rows = re.findall(r'<tr data-overlap-method="([a-z]+)">(.*?)</tr>', PAGE.read_text(), re.S)
    assert [view for view, _ in rows] == list(VIEWS)
    for name, html in rows:
        data = result["views"][name]
        expected = list(map(str, (data["candidate_count"], data["verified"], len(data["missed"]))))
        assert re.findall(r"<td>([^<]+)</td>", html) == expected, (name, expected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    options = parser.parse_args()
    report = run(json.loads((EVIDENCE / "inputs.json").read_text()))
    path = EVIDENCE / "results.json"
    if options.record:
        with path.open("x") as out:
            json.dump(report, out, indent=2)
            out.write("\n")
    else:
        assert json.loads(json.dumps(report)) == json.loads(path.read_text())
        verify_page(report)
    print(json.dumps({"views": {name: [row["candidate_count"], row["verified"], len(row["missed"])]
                               for name, row in report["views"].items()}, "crossing": report["crossing_components"],
                      "containment": report["below_threshold_containment"]}, ensure_ascii=False))
