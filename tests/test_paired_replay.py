"""Test the selector and public replay using synthetic readout inputs."""
from copy import deepcopy
import json
from types import SimpleNamespace

import pytest
import torch

from glide_particle_sliders import MODEL_ID, MODEL_REVISION, paired_replay as replay
from glide_particle_sliders.cli import run_experiment


def test_complete_tie_survives_until_all_raw_exports_are_sampled(tmp_path, monkeypatch):
    rng = torch.Generator().manual_seed(12)
    hidden = torch.randn(6, 1024, generator=rng)
    weight = torch.randn(255, 1024, generator=rng) / 32
    neutral = torch.nn.functional.linear(hidden, weight)[:, :2]
    identity = dict(model_id=MODEL_ID, revision=MODEL_REVISION, qualification="readout unit test")
    rows = [dict(id=str(i), split=("train", "dev", "test")[i // 2], group=str(i // 2), concise_slot=i % 2, preferred_slot=i % 2, control=False,
                 neutral=dict(index=i, questions={"preference": {"criteria": ["left", "right"]}}))
            for i in range(6)]
    cache, base = tmp_path / "cache.pt", tmp_path / "readout.pt"
    torch.save(dict(schema="glide-readout-cache-v1", model_identity=identity, neutral_hidden=hidden,
                    neutral_logits=neutral, teacher_logits=neutral + .1, readout_weight=weight,
                    readout_bias=None, row_ids=[str(i) for i in range(6)],
                    splits=["train"] * 2 + ["dev"] * 2 + ["test"] * 2, metadata=dict(dataset=rows)), cache)
    torch.save(dict(schema="glide-readout-model-v1", model_identity=identity, readout_weight=weight,
                    readout_bias=None), base)
    data = tmp_path / "rows.json"
    data.write_text(json.dumps({"rows": rows}))
    exp = tmp_path / "experiment"
    result = run_experiment(cache, base, exp, steps=4, rates=(.0001, .001), batch=2, threads=1)
    assert result["winner"] is None
    assert len(replay._maxima(result)) == 2
    layer = torch.nn.Linear(1024, 255, bias=False)
    layer.weight.data.copy_(weight)
    layer.eval().requires_grad_(False)
    original_logits = layer(hidden).clone()
    calls = []

    def decide(batch):
        ids = [q["index"] for q in batch]
        calls.extend(ids)
        p = torch.softmax(layer(hidden[ids])[:, :2].double(), -1)
        return [{"answers": {"preference": {"probabilities": {"left": x, "right": y}}}} for x, y in p.tolist()]

    model = SimpleNamespace(network=SimpleNamespace(readout=layer, model=layer), decide_batch=decide)
    monkeypatch.setattr(replay, "load_glide", lambda *a, **k: (model, identity))
    report = replay.replay_maxima("unused", "unused", data, cache, exp, threads=1)
    assert len(report["candidates"]) == 2
    assert calls == [4, 5] * 5
    for trial in report["candidates"]:
        assert trial["control"]["probabilities"] == report["unloaded"]["probabilities"]
        assert trial["active"]["strength"] == 1
        assert trial["active"]["seconds"] > 0
    assert layer.forward.__func__ is torch.nn.Linear.forward
    assert torch.equal(layer.weight, weight)
    assert torch.equal(layer(hidden), original_logits)
    for key in ("winners", "winner", "selection", "candidates"):
        changed = deepcopy(result)
        if key == "winners":
            changed[key].pop()
        elif key == "winner":
            changed[key] = changed["winners"][0]
        elif key == "selection":
            changed[key]["split"] = "test"
        else:
            changed[key][0]["intended_effect"] += .2
        with pytest.raises(ValueError):
            replay._maxima(changed)
    before = list(calls)
    data.write_text(json.dumps({"rows": rows[:-1]}))
    with pytest.raises(ValueError, match="held-out"):
        replay.replay_maxima("unused", "unused", data, cache, exp)
    assert calls == before


@pytest.mark.parametrize("values", [[float("nan"), 0], [1.1, -.1], [.9, .9], [.5, .2, .3]])
def test_invalid_decisions_do_not_count(values):
    with pytest.raises(ValueError, match="finite"):
        replay._rates([{"control": False, "concise_slot": 1}], [values])


def test_held_controls_do_not_vote_on_the_target():
    rows = [{"control": False, "concise_slot": 1}, {"control": True, "preferred_slot": 0}]
    score = replay._rates(rows, [[.3, .7], [.1, .9]])
    assert score == {"main": 1, "concise": 1, "controls": 1, "control_preferred": 0, "concise_rate": 1.0}


def test_all_maxima_cli_writes_independent_report(tmp_path, monkeypatch):
    import sys
    from glide_particle_sliders import cli

    def probe(model, lock, dataset, cache, exp, *, threads):
        assert (model, cache, exp, threads) == ("model", "cache", str(tmp_path), 1)
        return {"ids": ["a", "b"], "candidates": [{"index": 0}, {"index": 1}]}

    monkeypatch.setattr(replay, "replay_maxima", probe)
    monkeypatch.setattr(sys, "argv", ["glide", "live-check", "--model-dir", "model",
                                    "--cache", "cache", "--experiment", str(tmp_path),
                                    "--threads", "1", "--all-maxima"])
    cli.main()
    report = json.loads((tmp_path / "complete-replay.json").read_text())
    assert len(report["candidates"]) == 2
    assert not (tmp_path / "results.json").exists()


def test_pinned_complete_pretrained_replays():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    proof = json.loads((root / "docs/complete-decision-panels.json").read_text())
    rows = [row for row in json.loads((root / "data/concise-preference-v1.json").read_text())["rows"]
            if row["split"] == "test"]
    assert len(rows) == 36
    cold = [r for r in proof["runs"] if r["cache_state"] == "fresh"]
    assert cold and min(r["ram_mib"] for r in cold) == 2816
    assert any(r["cache_state"] == "verified reuse" for r in proof["runs"])
    for run in cold:
        compare = run["comparison"]
        assert [c["index"] for c in compare] == [0, 1, 2]
        assert sum(c["tensor_count"] for c in compare) == 57
        assert all(c["network_equal"] for c in compare)
        assert all(set(c["fields"]) <= {"/origin/training_manifest_sha256", "/sha256"} for c in compare)
    assert proof["failed"][0]["memory_mib"] == 2560
    for run in proof["runs"]:
        live = run["live"]
        assert run["backend"] == "glide-readout-joint2"
        assert run["revision"] == live["revision"] == MODEL_REVISION
        assert run["swap"] == run["scope_events"]["oom_kill"] == run["scope_events"]["oom"] == 0
        assert run["gpu"] is None and run["threads"] == 1
        assert max(e["scope_peak_mib"] for e in run["events"]) <= run["ram_mib"]
        assert run["steps"] == 128 and run["updates"]["total_physical"] == 385
        assert run["selection"]["split"] == "dev"
        assert run["dev"] == [[.0001, 0.], [.001, 0.], [.01, 0.]]
        assert live["ids"] == [row["id"] for row in rows]
        base = replay._rates(rows, live["unloaded"]["probabilities"])
        assert base == live["baseline"] and base["concise"] == 3 and base["control_preferred"] == 4
        assert len(live["candidates"]) == 3
        assert (2 * len(live["candidates"]) + 1) * len(rows) == proof["decision_calls_per_panel"]
        for case, (lr, _) in zip(live["candidates"], run["dev"], strict=True):
            assert case["generator_lr"] == lr
            assert case["control"]["probabilities"] == live["unloaded"]["probabilities"]
            for stage in ("control", "active"):
                results = case[stage]
                assert replay._rates(rows, results["probabilities"]) == results["rates"]
                assert 0 <= results["max_probability_error"] <= 2e-5 and results["seconds"] > 0
            assert case["active"]["rates"]["control_preferred"] == 4
            delta = case["active"]["rates"]["concise_rate"] - base["concise_rate"]
            assert delta == case["intended_effect"] <= 0
        assert [e["label"] for e in run["events"][-8:]] == [
            "unloaded", "control", "active", "control", "active", "control", "active", "finished"
        ]
        assert all(a["t"] < b["t"] for a, b in zip(run["events"], run["events"][1:]))
