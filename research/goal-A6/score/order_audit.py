"""Counterfactual order-averaged decisions on saved logits, with native OFF."""
from collections import defaultdict
import torch

from score.decisions import score, summary


def audit(detail, rows):
    pairs = defaultdict(list)
    ids = {r["id"]: r for r in rows}
    records = detail["rows"]
    on = torch.tensor([r["on"]["logits"] for r in records], dtype=torch.float64)
    off = torch.tensor([r["off"]["logits"] for r in records], dtype=torch.float64)
    collapsed = torch.empty_like(on)
    for i, record in enumerate(records):
        pairs[record["group"]].append(i)
    for group, pair in pairs.items():
        if len(pair) != 2:
            raise ValueError(f"unpaired group {group}")
        i, j = pair
        def choices(index):
            return tuple(ids[records[index]["id"]]["neutral"]["questions"]["preference"]["criteria"].values())
        if choices(i) != choices(j)[::-1]:
            raise ValueError(f"not an option reversal: {group}")
        # Align by content before averaging; take log probabilities for the
        # two-choice decision/calibration reader. Native logits stay intact.
        logp = torch.logaddexp(on[i].log_softmax(0), on[j].log_softmax(0).flip(0)) - __import__("math").log(2)
        collapsed[i], collapsed[j] = logp, logp.flip(0)
    aggregate = score([ids[r["id"]] for r in records], off, collapsed)
    return dict(native_margin=detail["margin"], probability_readout=summary(aggregate),
                calibration_fit=False, encoder_orders_required=2)
