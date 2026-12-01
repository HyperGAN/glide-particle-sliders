"""Replay the original arm-04 export in its archived environment, without updates."""
import argparse
import json
from pathlib import Path

import torch
from glide_particle_sliders import binding_normalized_v3 as binding
from glide_particle_sliders.native import sha256
from particle_sliders.inference import open_inference
from score.decisions import score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    root = args.artifacts
    raw = root / "hpo-v5/arm-04/raw-inference.pt"
    readout = root / "readout-v2.pt"
    cache = root / "label-probe-inputs-v1/synthetic-label-cache.pt"
    other = root / "hpo-v5/fresh-confirmation/fresh-cache.pt"
    expected = {"raw": "217fc35beacb3e622e38fc6f6d9a7ea05d59da39c011eebe708f844c787f7c5d",
                "readout": "46a3b9d898195ee3ab75f54d9dd6c344d7380dc9406f97be9c6b24aee5dff9d3",
                "training_cache": "a614394667fa35027cde522a9ab272c3a80f38d9c3a421206d41a684dc6b0671"}
    hashes = dict(raw=sha256(raw), readout=sha256(readout), training_cache=sha256(cache))
    if hashes != expected:
        raise ValueError("historical assets differ")
    a, b = [torch.load(f, map_location="cpu", weights_only=True) for f in (cache, other)]
    if not torch.equal(a["readout_weight"], b["readout_weight"]) or a["model_identity"] != b["model_identity"]:
        raise ValueError("historical panels have different encoder or readout identities")
    dev = [i for i, s in enumerate(a["splits"]) if s == "dev"]
    unrelated = [i for i, r in enumerate(b["rows"]) if r["split"] == "unrelated"]
    rows = [dict(r, kind="control" if r["control"] else "target") for i in dev for r in [a["metadata"]["dataset"][i]]]
    rows += [dict(b["rows"][i], kind="unrelated") for i in unrelated]
    hidden = torch.cat([a["neutral_hidden"][dev], b["neutral_hidden"][unrelated]])
    native = torch.nn.functional.linear(hidden, a["readout_weight"])[:, :2]
    with open_inference(raw, backend=binding.INFERENCE, operation="response",
                        options={"readout_file": str(readout)}) as inference:
        off = inference.response(hidden=hidden, strength=0.)
        if not torch.equal(native, off):
            raise ValueError("historical OFF mismatch")
        result = score(rows, off, inference.response(hidden=hidden, strength=1.))
    args.output.write_text(json.dumps(dict(hashes=hashes, unrelated_cache=sha256(other),
                           metrics=result, seed=7, strength=1., off_exact=True), indent=1) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k not in ("orders", "rows")}, sort_keys=True))


if __name__ == "__main__":
    main()
