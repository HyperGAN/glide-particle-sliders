"""Run the product CLI, then replay normalized-v3 on the actual public encoder."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import torch
from glide_particle_sliders import binding_normalized_v3 as binding
from glide_particle_sliders.binding import load_readout_file
from glide_particle_sliders.cli import write_json
from glide_particle_sliders.native import encode_requests, load_glide, public_probability_error, sha256
from particle_sliders.inference import native_identity, read_inference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "readout", "dataset", "cache", "run"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--strength", required=True, type=float)
    args = parser.parse_args()
    if os.getenv("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("requires explicitly disabled CUDA")
    evidence = json.loads((args.run / "test.json").read_text())
    if str(args.strength) not in evidence["details"]:
        raise ValueError("strength lacks held-out evidence")
    raw = args.run / "raw-inference.pt"
    if sha256(raw) != evidence["raw_sha256"]:
        raise ValueError("live RAW differs from held-out evaluation")
    packet = read_inference(raw)
    exp = args.run / f"live-{args.strength:g}"
    exp.mkdir(exist_ok=True)
    write_json(exp / "results.json", dict(cache_sha256=sha256(args.cache), winner=dict(export=str(raw),
               completed_steps=512, export_packet_sha256=packet["sha256"])))
    command = [str(Path(sys.executable).parent / "glide-particle-sliders"), "live-check",
               "--model-dir", str(args.model), "--dataset", str(args.dataset), "--cache", str(args.cache),
               "--experiment", str(exp), "--threads", "1"]
    cli = subprocess.run(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    write_json(exp / "product-cli.json", dict(command=command, exit_code=cli.returncode,
                                             tail=cli.stdout.splitlines()[-8:]))
    cache = load_readout_file(args.cache, cache=True)
    readout = load_readout_file(args.readout)
    rows = json.loads(args.dataset.read_text())["rows"]
    if rows != cache["metadata"]["dataset"] or readout["model_identity"] != cache["model_identity"]:
        raise ValueError("dataset/readout differs from scoring cache")
    indices = [i for i, r in enumerate(rows) if r["split"] == "test"][:4]
    requests = [rows[i]["neutral"] for i in indices]
    model, identity = load_glide(args.model, "native-model.lock.json", threads=1)
    if identity != cache["model_identity"] or not torch.equal(model.network.readout.weight, readout["readout_weight"]):
        raise ValueError("live encoder/readout differs")
    hidden, _, _ = encode_requests(model, requests, batch_size=2)
    native_logits = model.network.readout(hidden)[:, :2].detach()
    seed = packet["specification"]["configuration"]["seed"]
    slider = binding.NormalizedReadoutSlider(model.network.readout, model_identity=identity,
                                            center=torch.zeros(1024), rms=torch.ones(()), seed=seed)
    try:
        adapter = binding.NormalizedNativeResponse(slider)
        actual = native_identity(adapter, model_identity=adapter.model_identity, protocol=binding.PROTOCOL)
        if packet["selection"] != "raw" or actual != packet["specification"]["identity"]:
            raise ValueError("v3 inference identity differs")
        slider.network.load_state_dict(packet["network"], strict=True)
        if not torch.equal(native_logits, slider.response(hidden, strength=0.)):
            raise ValueError("live strength zero differs from native head")
        errors = {}
        for alpha in sorted({0., .5, 1., args.strength}):
            with slider.scaled(alpha):
                answers = model.decide_batch(requests)
            expected = slider.response(hidden, strength=alpha).detach().double().softmax(-1)
            errors[str(alpha)] = public_probability_error(requests, expected, answers)
            if errors[str(alpha)] > 2e-5:
                raise ValueError(f"public decision differs at strength {alpha}")
        write_json(exp / "v3-replay.json", dict(raw_sha256=sha256(raw), strength=args.strength,
                   rows=[rows[i]["id"] for i in indices], maximum_probability_errors=errors,
                   zero_exact=True, model_revision=identity["revision"], product_cli_exit=cli.returncode))
    finally:
        slider.close()


if __name__ == "__main__":
    main()
