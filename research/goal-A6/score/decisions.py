"""Matched decisions on the two native option logits. Slots are zero based."""
from collections import defaultdict
from statistics import mean, stdev

import torch


def calibration(observations):
    """Top-label ECE; stable row-id tie break, 10 equal-count bins (empty bins have zero weight)."""
    ordered = sorted(observations, key=lambda obs: (obs[0], obs[2]))
    bins = torch.tensor_split(torch.arange(len(ordered)), 10)
    return sum(abs(sum(ordered[i][0] - ordered[i][1] for i in ix.tolist()))
               for ix in bins) / len(ordered)


def score(rows, off, on):
    if off.shape != on.shape or tuple(on.shape) != (len(rows), 2):
        raise ValueError("expected one matched pair of two-choice logits per row")
    if not torch.isfinite(off).all() or not torch.isfinite(on).all():
        raise ValueError("nonfinite decision logits")
    results, by_group = [], defaultdict(list)
    calibration_rows = {"on": [], "off": []}
    for r, native, adapted in zip(rows, off.double(), on.double(), strict=True):
        slot = r["preferred_slot"]
        record = dict(id=r["id"], group=r["group"], kind=r["kind"], slot=slot)
        for tag, logits in (("off", native), ("on", adapted)):
            chosen = logits.argmax().item()
            prob = logits.softmax(0)[chosen].item()
            record[tag] = dict(logits=logits.tolist(), margin=(logits[slot] - logits[1-slot]).item(),
                               choice=chosen, intended=int(chosen == slot))
            if r["kind"] == "control":
                calibration_rows[tag].append((prob, chosen == slot, r["id"]))
        record["margin_gain"] = record["on"]["margin"] - record["off"]["margin"]
        record["flipped"] = record["on"]["choice"] != record["off"]["choice"]
        results.append(record)
        if r["kind"] == "target":
            by_group[r["group"]].append(record)
    if not by_group or not calibration_rows["off"] or not any(r["kind"] == "unrelated" for r in rows):
        raise ValueError("target, control and unrelated panels required")
    orders = {}
    for group, pair in by_group.items():
        if len(pair) != 2 or {r["slot"] for r in pair} != {0, 1}:
            raise ValueError(f"missing reversed target pair {group}")
        orders[group] = pair[0]["on"]["intended"] == pair[1]["on"]["intended"]
    targets = [r for pair in by_group.values() for r in pair]
    ece = {k: calibration(v) for k, v in calibration_rows.items()}
    flips = {k: sum(r['flipped'] for r in results if r['kind'] == k) for k in ('control', 'unrelated')}
    return dict(margin=mean(r["margin_gain"] for r in targets),
                off=mean(r["off"]["margin"] for r in targets),
                on=mean(r["on"]["margin"] for r in targets),
                flip_gain=mean(r["on"]["intended"] - r["off"]["intended"] for r in targets),
                consistency=sum(orders.values()), scenarios=len(orders), orders=orders,
                collateral=sum(flips.values()), collateral_by_kind=flips,
                ece=ece["on"], off_ece=ece["off"], rows=results)


def summary(metrics):
    return {k: v for k, v in metrics.items() if k not in ("rows", "orders")}


def pick_alpha(scores):
    """Maximize development margin within the same RAW's strength-one constraints."""
    default = scores["1.0"]
    eligible = [a for a in ("0.75", "1.0", "1.25")
                if scores[a]["flip_gain"] >= default["flip_gain"]
                and scores[a]["consistency"] >= default["consistency"] - 1
                and scores[a]["collateral"] <= default["collateral"] + 1
                and scores[a]["ece"] <= default["ece"] + .01]
    return min(eligible, key=lambda a: (-scores[a]["margin"], float(a)))


def gates(base, arm):
    if len(base) != 5 or len(arm) != 5 or [r["seed"] for r in base] != [r["seed"] for r in arm]:
        raise ValueError("five matched training seeds required")
    def average(panel, key):
        return mean(r["metrics"][key] for r in panel)

    baseline_margin = average(base, "margin")
    threshold = max(.1 * baseline_margin, stdev(r["metrics"]["margin"] for r in base))
    gain = average(arm, "margin") - baseline_margin
    wins = sum(c["metrics"]["margin"] > b["metrics"]["margin"] for b, c in zip(base, arm, strict=True))
    tests = dict(margin=gain >= threshold, ordering=wins >= 4,
                 flip=average(arm, "flip_gain") >= average(base, "flip_gain"),
                 consistency=average(arm, "consistency") >= average(base, "consistency") - 1,
                 collateral=average(arm, "collateral") <= average(base, "collateral") + 1,
                 calibration=average(arm, "ece") <= average(base, "ece") + .01,
                 off=all(r["off_exact"] for r in arm),
                 monotone=sum(r["monotone"] for r in arm) >= 4)
    return dict(passed=all(tests.values()), tests=tests, gain=gain, threshold=threshold, wins=wins)
