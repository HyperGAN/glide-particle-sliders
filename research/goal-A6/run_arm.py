"""One pinned GLiDE RAW512 on CPU, or score its frozen export on one panel."""
import argparse
import json
import os
from pathlib import Path

import torch
from glide_particle_sliders import binding_normalized_v3 as backend
from glide_particle_sliders.binding import load_readout_file
from glide_particle_sliders.cli import source_receipt, write_json
from glide_particle_sliders.native import sha256
from particle_sliders.inference import open_inference, read_inference
from score.decisions import pick_alpha, score, summary
from score.order_audit import audit


def train(args):
    root = args.out
    root.mkdir(parents=True, exist_ok=True)
    raw = root / "raw-inference.pt"
    if (root / "catastrophic.json").exists():
        raise RuntimeError("an earlier qualified integrity failure stopped this seed; see catastrophic.json")
    cfg = backend.config(cache_file=str(args.cache.resolve()), steps=512, batch=args.batch,
                         seed=args.seed, critic="residual64", device="cpu", ema_decay=None,
                         lr=.001, d_lr_mult=3., prior_lr_mult=3.)
    if (root / "training.json").exists():
        record = json.loads((root / "training.json").read_text())
        if record["config"] != cfg.as_dict() or record["cache_sha256"] != sha256(args.cache) or record["raw_sha256"] != sha256(raw):
            raise ValueError("existing training identity differs")
        return
    packet = load_readout_file(args.cache, cache=True)
    dev_indices = [i for i, split in enumerate(packet["splits"]) if split == "dev"]
    probe = packet["neutral_hidden"][dev_indices]
    exact_off = torch.nn.functional.linear(probe, packet["readout_weight"])[:, :2]
    with backend.BACKEND.open(cfg) as session:
        if session.ema.decay is not None or session.ema.values is not None:
            raise ValueError("weight EMA enabled")
        checkpoints = [128, 256, 384, 512]
        available = [i for i in checkpoints if (root / f"full-{i}.pt").is_file()]
        if available:
            from particle_sliders.lifecycle import read_packet
            session.restore(read_packet(root / f"full-{max(available)}.pt"))
        for stop in checkpoints:
            if stop <= session.game.completed_steps:
                continue
            session.train(stop_after=stop)
            if session.game.completed_steps != stop:
                raise ValueError("incomplete training interval")
            slider = session.game.backend.slider
            with torch.no_grad():
                if not torch.equal(slider.response(probe, strength=0.), exact_off):
                    raise FloatingPointError(f"broken native OFF at step {stop}")
                on = slider.response(probe, strength=1.)
                if on.shape != exact_off.shape or not torch.isfinite(on).all():
                    raise FloatingPointError(f"invalid native choices at step {stop}")
            session.checkpoint(root / f"full-{stop}.pt")
            print(json.dumps({"updates": stop, "budget": 512}), flush=True)
        if not raw.exists():
            session.export_inference(raw, selection="raw")
        hidden = packet["neutral_hidden"][:2]
        expected = session.game.backend.slider.response(hidden).detach()
        with open_inference(raw, backend=backend.INFERENCE, operation="response",
                            options={"readout_file": str(args.readout)}) as inference:
            if not torch.equal(inference.response(hidden=hidden), expected):
                raise ValueError("RAW reload differs from trained readout")
        write_json(root / "training.json", dict(config=cfg.as_dict(), updates=512, source=source_receipt(),
                   cache_sha256=sha256(args.cache), readout_sha256=sha256(args.readout),
                   raw_sha256=sha256(raw), final_full_sha256=sha256(root / "full-512.pt"),
                   ema_decay=session.ema.decay))


def evaluate(args):
    raw = args.out / "raw-inference.pt"
    record = json.loads((args.out / "training.json").read_text())
    if record["cache_sha256"] != sha256(args.cache) or record["readout_sha256"] != sha256(args.readout) or record["raw_sha256"] != sha256(raw):
        raise ValueError("evaluation files differ from training")
    config = record["config"]["options"]
    if config["seed"] != args.seed or config["batch"] != args.batch:
        raise ValueError("seed or batch differs")
    panel = load_readout_file(args.cache, cache=True)
    ids = [i for i, s in enumerate(panel["splits"]) if s == args.split]
    hidden = panel["neutral_hidden"][ids]
    native = torch.nn.functional.linear(hidden, panel["readout_weight"])[:, :2]
    rows = [panel["metadata"]["dataset"][i] for i in ids]
    scorefile = args.out / f"{args.split}.json"
    if args.split == "dev":
        strengths = [0., .5, .75, 1., 1.25]
    else:
        development = json.loads((args.out / "dev.json").read_text())
        if development["raw_sha256"] != record["raw_sha256"]:
            raise ValueError("development RAW differs")
        strengths = sorted({0., .5, 1., float(development["alpha"])})
    with open_inference(raw, backend=backend.INFERENCE, operation="response",
                        options={"readout_file": str(args.readout)}) as inference:
        outputs = {str(a): inference.response(hidden=hidden, strength=a) for a in strengths}
    if not torch.equal(native, outputs["0.0"]):
        raise ValueError("OFF differs from native readout")
    metrics = {a: score(rows, native, on) for a, on in outputs.items()}
    alpha = pick_alpha(metrics) if args.split == "dev" else development["alpha"]
    write_json(scorefile, dict(seed=args.seed, batch=args.batch, split=args.split, alpha=alpha,
               raw_sha256=record["raw_sha256"], off_exact=True,
               monotone=0 <= metrics["0.5"]["margin"] <= metrics["1.0"]["margin"],
               metrics={a: summary(v) for a, v in metrics.items()},
               order_audit=audit(metrics["1.0"], rows),
               details={a: metrics[a] for a in {"1.0", alpha}}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True, choices=range(1, 6))
    parser.add_argument("--batch", type=int, required=True, choices=(8, 16))
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--readout", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("set CUDA_VISIBLE_DEVICES to the empty string")
    memory = Path("/proc/meminfo").read_text().split("MemAvailable:", 1)[1].split()[0]
    if int(memory) < 16 * 1024**2:
        raise RuntimeError("less than 16 GiB available")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    try:
        if args.split == "dev":
            train(args)
        evaluate(args)
    except FloatingPointError as error:
        write_json(args.out / "catastrophic.json", dict(error=str(error), seed=args.seed, batch=args.batch))
        raise
    print(json.dumps({"seed": args.seed, "batch": args.batch, "split": args.split,
                      "packet_sha256": read_inference(args.out / "raw-inference.pt")["sha256"]}))


if __name__ == "__main__":
    main()
