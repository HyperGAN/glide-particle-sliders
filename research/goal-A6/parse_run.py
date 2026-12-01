"""Read product pins and exact files that generated each native result."""
import json
import re
import subprocess
import tomllib
from pathlib import Path


def parse(prod, out=None, split="dev", tuned=False):
    root = Path(prod)
    deps = tomllib.loads((root / "pyproject.toml").read_text())["project"]["dependencies"]
    pin = next(re.search(r"@([a-f0-9]{40})#", d)[1] for d in deps if d.startswith("particle-sliders-core "))
    # Resolve the core manifest at the Git pin, rather than using the application
    # version or a transient environment as the declared ParticleGAN dependency.
    core = Path(__import__("os").environ["A6_CORE_REPO"])
    manifest = subprocess.check_output(["git", "-C", core, "show", f"{pin}:packages/particle-sliders-core/pyproject.toml"], text=True)
    pg = next(d.split("==")[1] for d in tomllib.loads(manifest)["project"]["dependencies"] if d.startswith("particlegan=="))
    parsed = dict(core_commit=pin, particlegan=pg)
    if out is None:
        return parsed
    out = Path(out)
    trained = json.loads((out / "training.json").read_text())
    result = json.loads((out / f"{split}.json").read_text())
    strength = result["alpha"] if tuned else "1.0"
    values = result["details"][strength]
    if trained["source"]["core_commit"] != pin or trained["source"]["packages"]["particlegan"]["version"] != pg:
        raise ValueError("run differs from product pins")
    if result["raw_sha256"] != trained["raw_sha256"]:
        raise ValueError("score and training RAW differ")
    return dict(**parsed, raw_sha256=trained["raw_sha256"], teacher_cache_sha256=trained["cache_sha256"],
                readout_sha256=trained["readout_sha256"], strength=float(strength),
                score=dict(name="intended margin ON minus OFF", per_seed=[values["margin"]],
                           off=[values["off"]], on=[values["on"]]),
                metrics=dict(**values, off_exact=result["off_exact"], monotone=result["monotone"],
                             strength_curve=result["metrics"]), updates=trained["updates"], seed=result["seed"],
                runtime={k: v["version"] for k, v in trained["source"]["packages"].items()})
