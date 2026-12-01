"""Independently reconstruct row-level metrics and gates from the central A6 receipts."""
import argparse
import json
from math import exp, isclose
from pathlib import Path
from statistics import mean, stdev


def eq(actual, expected):
    if not isclose(actual, expected, abs_tol=1e-12, rel_tol=1e-12):
        raise AssertionError((actual, expected))


def ece(observations):
    ordered = sorted(observations, key=lambda item: (item[0], item[2]))
    size, larger = divmod(len(ordered), 10)
    start, total = 0, 0.
    for index in range(10):
        count = size + int(index < larger)
        total += abs(sum(p - hit for p, hit, _ in ordered[start:start+count]))
        start += count
    return total / len(ordered)


def check(receipt):
    metrics = receipt["metrics"]
    records = metrics["rows"]
    for tag in ("off", "on"):
        margins, decisions, controls, groups = [], [], [], {}
        for r in records:
            a, b = r[tag]["logits"]
            chosen = int(b > a)
            score = (a-b) * (1 if r["slot"] == 0 else -1)
            eq(score, r[tag]["margin"])
            assert chosen == r[tag]["choice"]
            hit = chosen == r["slot"]
            assert hit == r[tag]["intended"]
            if r["kind"] == "target":
                margins.append(score)
                decisions.append(hit)
                groups.setdefault(r["group"], []).append(hit)
            elif r["kind"] == "control":
                controls.append((1/(1+exp(-abs(a-b))), int(hit), r["id"]))
        eq(mean(margins), metrics[tag])
        eq(ece(controls), metrics["off_ece" if tag == "off" else "ece"])
        if tag == "off":
            baseline = mean(decisions)
        else:
            eq(mean(decisions)-baseline, metrics["flip_gain"])
            assert all(len(pair) == 2 for pair in groups.values())
            assert {g: p[0] == p[1] for g, p in groups.items()} == metrics["orders"]
            assert sum(metrics["orders"].values()) == metrics["consistency"]
    eq(metrics["on"] - metrics["off"], metrics["margin"])
    eq(metrics["margin"], receipt["score"]["per_seed"][0])
    collateral = sum(r["on"]["choice"] != r["off"]["choice"] for r in records if r["kind"] != "target")
    assert collateral == metrics["collateral"] and metrics["off_exact"]
    assert receipt["exit_code"] == 0 and len(receipt["raw_sha256"]) == 64


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("central", type=Path)
    root = parser.parse_args().central
    entries = [json.loads(line) for line in (root / "docs/research/ledger/A6.jsonl").read_text().splitlines()]
    seen, count = {}, 0
    for entry in entries:
        rep = entry["reproduced"]
        files = rep["receipts"]["native"]
        seeds = []
        for i, file in enumerate(files):
            r = json.loads((root / file).read_text())
            check(r)
            seeds += r["training_seeds"]
            assert r["product_commit"] == entry["head_sha"]
            eq(r["score"]["per_seed"][0], rep["values"]["arm"][i])
            if r["arm"] != "historical-glide-arm04":
                batch = 16 if "batch16" in r["arm"] else 8
                concept = "concision" if "concision" in r["arm"] else "uncertainty"
                identity = (r["raw_sha256"], r["teacher_cache_sha256"], r["readout_sha256"])
                key = (concept, batch, r["seed"])
                assert seen.setdefault(key, identity) == identity
            count += 1
        assert seeds == rep["seeds"]
        decision = entry.get("decision")
        if decision:
            a, b = rep["values"]["arm"], rep["values"]["baseline"]
            eq(mean(a)-mean(b), decision["gain"])
            eq(max(.1*mean(b), stdev(b)), decision["threshold"])
            assert sum(x > y for x, y in zip(a, b, strict=True)) == decision["wins"]
            assert decision["passed"] == all(decision["tests"].values())
    print(f"{len(entries)} arms, {count} receipts, {len(seen)} distinct current fits")


if __name__ == "__main__":
    main()
