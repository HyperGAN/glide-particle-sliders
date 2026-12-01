"""Clean replay of RAW decisions and the frozen selection without repeating an update."""
import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch

from campaign import CONCEPTS, SEEDS, freeze, run_dir
from run_arm import evaluate


def same(a, b):
    if json.loads(a.read_bytes()) != json.loads(b.read_bytes()):
        raise ValueError(f"replay differs: {a.name} at {a.parent.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("assets", type=Path)
    parser.add_argument("scratch", type=Path)
    options = parser.parse_args()
    if os.getenv("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("disable CUDA")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    options.scratch.mkdir(parents=True, exist_ok=False)
    checked = 0
    for split in ("dev", "test"):
        for concept in CONCEPTS:
            cache = f"{concept}-label.pt" if concept == "concision" else f"{concept}-native.pt"
            for batch in (8, 16):
                for seed in SEEDS:
                    source = run_dir(options.runs.resolve(), concept, batch, seed)
                    saved = source / f"{split}.json"
                    if split == "test" and not saved.exists():
                        continue
                    out = options.scratch / source.name
                    if split == "dev":
                        out.mkdir()
                        for name in ("training.json", "raw-inference.pt"):
                            (out / name).symlink_to(source / name)
                    evaluate(SimpleNamespace(out=out, split=split, batch=batch, seed=seed,
                             cache=options.assets / cache, readout=options.assets / f"{concept}-readout.pt"))
                    same(out / saved.name, saved)
                    checked += 1
        if split == "dev":
            freeze(options.scratch)
            same(options.scratch / "frozen.json", options.runs / "frozen.json")
    print(f"{checked} scored RAW panels exactly match; development selection reproduced")


if __name__ == "__main__":
    main()
