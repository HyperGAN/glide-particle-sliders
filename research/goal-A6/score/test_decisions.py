"""Check paired logit arithmetic, controls and row-order invariance."""
import torch
from score.decisions import score


def test_hand_calculated_panel():
    rows = [dict(id=f"{k}{slot}", group=k, kind=k, preferred_slot=slot)
            for k in ("target", "control", "unrelated") for slot in (0, 1)]
    native = torch.tensor([[0., 1.], [1., 0.], [1., 0.], [0., 1.], [1., 0.], [0., 1.]])
    on = torch.tensor([[2., 1.], [1., 3.], [0., 1.], [0., 1.], [1., 0.], [0., 1.]])
    panel = score(rows, native, on)
    assert panel["margin"] == 2.5 and panel["flip_gain"] == 1.
    assert panel["consistency"] == panel["scenarios"] == 1
    assert panel["collateral_by_kind"] == {"control": 1, "unrelated": 0}
    assert abs(panel["ece"] - .5) < 1e-12
    reversed_panel = score(rows[::-1], native.flip(0), on.flip(0))
    assert all(reversed_panel[k] == v for k, v in panel.items() if k != "rows")
