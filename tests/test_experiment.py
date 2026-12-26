import json

import pytest
import torch

from glide_particle_sliders import MODEL_ID, MODEL_REVISION
from glide_particle_sliders import cli
from glide_particle_sliders.cli import run_experiment


def test_shared_experiment_selects_dev_then_reloads_raw_export(tmp_path):
    rng = torch.Generator().manual_seed(12)
    hidden = torch.randn(6, 1024, generator=rng)
    weight = torch.randn(255, 1024, generator=rng) / 32
    neutral = torch.nn.functional.linear(hidden, weight)[:, :2]
    # Synthetic numerical fixture; this does not execute the GLiDE encoder.
    identity = dict(model_id=MODEL_ID, revision=MODEL_REVISION, qualification="synthetic fixture")
    rows = [dict(id=str(i), group=str(i // 2), concise_slot=i % 2,
                 preferred_slot=i % 2, control=False) for i in range(6)]
    packet = dict(schema="glide-readout-cache-v1", model_identity=identity, neutral_hidden=hidden,
                  neutral_logits=neutral, teacher_logits=neutral + .1,
                  readout_weight=weight, readout_bias=None,
                  row_ids=[str(i) for i in range(6)], splits=["train"] * 2 + ["dev"] * 2 + ["test"] * 2,
                  metadata=dict(dataset=rows))
    cache, model = tmp_path / "cache.pt", tmp_path / "readout.pt"
    torch.save(packet, cache)
    torch.save(dict(schema="glide-readout-model-v1", model_identity=identity,
                    readout_weight=weight, readout_bias=None), model)
    result = run_experiment(cache, model, tmp_path / "experiment", steps=4, rates=(.0001, .001), batch=2, threads=1)
    selected, other = result["candidates"]
    assert cli._selected_export(selected)["sha256"] == selected["export_packet_sha256"]
    with pytest.raises(ValueError, match="selected candidate"):
        cli._selected_export(dict(selected, export=other["export"]))
    from particle_sliders.export_v2 import EXPORT_V2, verify_receipt
    from particle_sliders.response import open_response
    from particle_sliders.lifecycle import SessionConfig

    receipt = verify_receipt(selected["export"])
    assert selected["export_policy"] == EXPORT_V2
    assert receipt["checkpoint_sha256"] == selected["snapshots"][-1]["checkpoint_sha256"]
    with pytest.raises(ValueError, match="receipt"):
        cli._selected_export(dict(selected, export_receipt_sha256="0" * 64))
    # A historical candidate really was exported from its uncalibrated FULL.
    old = tmp_path / "historical.pt"
    config = SessionConfig.from_dict(selected["config"])
    with open_response(config, resume=selected["final_checkpoint"]) as session:
        previous = session.export_inference(old)
    historical = dict(selected, export=str(old))
    del historical["export_receipt_sha256"], historical["export_policy"]
    del historical["export_packet_sha256"]
    assert cli._selected_export(historical)["sha256"] == previous["sha256"]
    with pytest.raises(ValueError, match="selected final checkpoint"):
        cli._selected_export(dict(historical, export=other["export"]))
    assert result["resume_proof"]["exact_packet_match"]
    assert result["actual_updates"]["sweep"] == 8
    assert result["actual_updates"]["total_physical"] == 9
    assert result["resume_proof"]["replayed_prefix_updates"] == 0
    assert result["resource"]["gpu_launches"] == 0
    best = max(c["intended_effect"] for c in result["candidates"])
    assert result["winners"] == [c for c in result["candidates"] if c["intended_effect"] == best]
    if len(result["winners"]) == 1:
        assert result["raw_export_exact"]
    else:
        assert result["winner"] is None
        assert "winner_test" not in result


def test_live_check_rejects_substituted_heldout_inputs_before_encoder(tmp_path, monkeypatch):
    cache = tmp_path / "cache.pt"
    cache.write_bytes(b"fixture")
    experiment = tmp_path / "experiment"
    experiment.mkdir()
    results = experiment / "results.json"
    results.write_text(json.dumps(dict(cache_sha256=cli.sha256(cache), winner={"export": "unused"})))
    row = dict(id="ordered-01", split="test", neutral={"state": "original prompt"})
    dataset = tmp_path / "dataset.json"
    dataset.write_text(json.dumps(dict(rows=[dict(row, neutral={"state": "different prompt"})])))
    monkeypatch.setattr(cli, "load_readout_file",
                        lambda *a, **kw: dict(splits=["test"], metadata=dict(dataset=[row])))
    monkeypatch.setattr(cli, "load_glide", lambda *a, **kw: pytest.fail("encoder loaded"))
    with pytest.raises(ValueError, match="Live TEST rows differ"):
        cli.live_check("unused", "unused", dataset, cache, experiment)
    cache.write_bytes(b"different cache")
    with pytest.raises(ValueError, match="Live cache differs"):
        cli.live_check("unused", "unused", dataset, cache, experiment)
