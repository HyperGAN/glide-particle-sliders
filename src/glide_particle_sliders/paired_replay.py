"""Exercise every dev maximum through GLiDE's full pretrained decision API."""
from __future__ import annotations

from hashlib import sha256 as checksum
import json
from pathlib import Path
from time import monotonic

import torch

from .binding import NativeReadoutResponse, PAIRED_NAMES, PROTOCOL, ReadoutSlider, load_readout_file
from .cli import _selected_export
from .native import load_glide, public_probability_error, sha256


def _maxima(result):
    candidates = result["candidates"]
    if not candidates or result["selection"]["split"] != "dev":
        raise ValueError("Expected a completed dev selection")
    horizon = result["selection"]["completed_updates"]
    if any(c["status"] != "completed" or c["completed_steps"] != horizon for c in candidates):
        raise ValueError("All candidates must finish the same horizon")
    if len({c["index"] for c in candidates}) != len(candidates):
        raise ValueError("Candidate identities must be unique")
    off = result["dev_baselines"]["off"]["concise_choice_rate_main"]
    for c in candidates:
        if c["intended_effect"] != c["dev"]["concise_choice_rate_main"] - off:
            raise ValueError("Selection must use matched concise-choice gain")
    best = max(c["intended_effect"] for c in candidates)
    maxima = [c for c in candidates if c["intended_effect"] == best]
    if result["winners"] != maxima or result["winner"] != (maxima[0] if len(maxima) == 1 else None):
        raise ValueError("The dev selection must retain all tied maxima")
    return maxima


def _probabilities(model, requests, expected, batch):
    outputs = []
    for start in range(0, len(requests), batch):
        outputs.extend(model.decide_batch(requests[start:start + batch]))
    maximum_error = public_probability_error(requests, expected, outputs)
    if maximum_error > 2e-5:
        raise RuntimeError("Full GLiDE decisions differ from the restored readout")
    pairs = []
    for request, answer in zip(requests, outputs, strict=True):
        p = answer["answers"]["preference"]["probabilities"]
        pairs.append([p[key] for key in request["questions"]["preference"]["criteria"]])
    return dict(max_probability_error=maximum_error, probabilities=pairs)


def _rates(rows, predictions):
    if len(rows) != len(predictions):
        raise ValueError("A prediction is required for each prompt")
    main = controls = concise = preferred = 0
    for row, pair in zip(rows, predictions):
        values = torch.tensor(pair, dtype=torch.float64)
        if (values.shape != (2,) or not torch.isfinite(values).all()
                or values.min() < 0 or values.max() > 1 or abs(values.sum().item() - 1) > 2e-5):
            raise ValueError("Expected a finite binary distribution")
        choice = values.argmax().item()
        if row["control"]:
            controls += 1
            preferred += int(choice == row["preferred_slot"])
        else:
            main += 1
            concise += int(choice == row["concise_slot"])
    if not main:
        raise ValueError("The held-out split needs at least one effect case")
    return dict(main=main, controls=controls, concise=concise, control_preferred=preferred,
                concise_rate=concise / main)


@torch.no_grad()
def replay_maxima(model_dir, lock_file, dataset_file, cache_file, experiment_dir, *, threads=1, batch=2, progress=None):
    """Load the frozen encoder once and compare every selected RAW at zero and one.

    Returns an independent report. No changes are made to training or selection.
    """
    from particle_sliders.inference import native_identity

    if type(batch) is not int or batch < 1:
        raise ValueError("A positive decision batch size is required")
    start = monotonic()
    report_path = Path(experiment_dir) / "results.json"
    record = report_path.read_bytes()
    result = json.loads(record)
    candidates = _maxima(result)
    if sha256(cache_file) != result["cache_sha256"]:
        raise ValueError("The frozen cache differs from the experiment")
    cache = load_readout_file(cache_file, cache=True)
    indices = [i for i, s in enumerate(cache["splits"]) if s == "test"]
    rows = [row for row in json.loads(Path(dataset_file).read_bytes())["rows"] if row["split"] == "test"]
    if not indices or rows != [cache["metadata"]["dataset"][i] for i in indices]:
        raise ValueError("The held-out cases changed")
    model, identity = load_glide(model_dir, lock_file, threads=threads)
    if identity != cache["model_identity"]:
        raise ValueError("The full model differs from the training model")
    hidden = cache["neutral_hidden"][indices]
    requests = [row["neutral"] for row in rows]
    loaded = monotonic()
    off = _probabilities(model, requests, torch.softmax(cache["neutral_logits"][indices].double(), -1), batch)
    baseline = _rates(rows, off["probabilities"])
    report = dict(schema="glide-complete-replay-v1", experiment_sha256=checksum(record).hexdigest(),
                  cache_sha256=result["cache_sha256"], revision=identity["revision"], batch=batch, threads=threads,
                  ids=[r["id"] for r in rows], load_s=loaded - start, unloaded=off,
                  unloaded_s=monotonic() - loaded, baseline=baseline, candidates=[])
    if progress:
        progress("unloaded", len(rows))
    for candidate in candidates:
        begin = monotonic()
        packet = _selected_export(candidate)
        name = candidate["config"]["backend"]
        if name not in PAIRED_NAMES:
            raise ValueError("This replay requires a paired GLiDE readout")
        slider = ReadoutSlider(model.network.readout, model_identity=identity, paired=True,
                               formulation=PAIRED_NAMES[name])
        try:
            native = NativeReadoutResponse(slider)
            bound = native_identity(native, model_identity=slider.model_identity, protocol=PROTOCOL)
            if packet["selection"] != "raw" or packet["specification"]["identity"] != bound:
                raise ValueError("The RAW selection or native identity differs")
            slider.network.load_state_dict(packet["network"], strict=True)
            direct = torch.nn.functional.linear(hidden, cache["readout_weight"])[:, :2]
            if not torch.equal(slider.response(hidden, strength=0.), direct):
                raise RuntimeError("Zero strength differs from the native readout")
            entry = dict(index=candidate["index"], generator_lr=candidate["generator_lr"],
                         raw_sha256=sha256(candidate["export"]), packet_sha256=packet["sha256"],
                         reload_s=monotonic() - begin)
            for mode, scale in (("control", 0.), ("active", 1.)):
                t = monotonic()
                expected = torch.softmax(slider.response(hidden, strength=scale).double(), -1)
                with slider.scaled(scale):
                    values = _probabilities(model, requests, expected, batch)
                entry[mode] = dict(**values, seconds=monotonic() - t, strength=scale,
                                   rates=_rates(rows, values["probabilities"]))
                if mode == "control" and values["probabilities"] != off["probabilities"]:
                    raise RuntimeError("Hooked strength zero changed the public decisions")
                if progress:
                    progress(mode, candidate["index"])
            entry["intended_effect"] = entry["active"]["rates"]["concise_rate"] - baseline["concise_rate"]
            report["candidates"].append(entry)
        finally:
            slider.close()
    if any(p.requires_grad for p in model.network.model.parameters()):
        raise RuntimeError("The pretrained encoder must stay frozen")
    report["elapsed_s"] = monotonic() - start
    return report
