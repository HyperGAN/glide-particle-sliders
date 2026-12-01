"""Run bounded A6 cells sequentially and freeze qualifying comparisons before testing."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shlex
from statistics import mean, stdev
import subprocess
import sys
import time

from score.decisions import gates

ROOT = Path(__file__).resolve().parents[2]
CONCEPTS = ("concision", "uncertainty")
SEEDS = range(1, 6)
CELLS = {"baseline": (8, False), "batch16": (16, False),
         "tuned": (8, True), "batch16-tuned": (16, True)}


def write(path, value):
    path.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")


def run_dir(runs, concept, batch, seed):
    return runs / f"{concept}-b{batch}-s{seed}"


def score_rows(runs, concept, slug, split):
    batch, tuned = CELLS[slug]
    rows = []
    for seed in SEEDS:
        panel = json.loads((run_dir(runs, concept, batch, seed) / f"{split}.json").read_text())
        alpha = panel["alpha"] if tuned else "1.0"
        rows.append(dict(seed=seed, metrics=panel["metrics"][alpha], monotone=panel["monotone"],
                         off_exact=panel["off_exact"], alpha=alpha))
    return rows


def launch(runs, concept, batch, seed, split):
    root = run_dir(runs, concept, batch, seed)
    root.mkdir(parents=True, exist_ok=True)
    target = root / f"{split}-execution.json"
    if target.is_file() and json.loads(target.read_text())["exit_code"] == 0:
        return
    env = dict(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    filename = f"{concept}-" + ("label.pt" if concept == "concision" else "native.pt")
    cmd = ["nice", "-n", "10", "timeout", "7200", sys.executable, "research/goal-A6/run_arm.py",
           "--batch", str(batch), "--seed", str(seed), "--cache", f"artifacts/a6/{filename}",
           "--readout", f"artifacts/a6/{concept}-readout.pt", "--out", str(root), "--split", split]
    start = datetime.now(timezone.utc).isoformat()
    t0 = time.perf_counter()
    log = root / f"{split}-{time.time_ns()}.log"
    with log.open("xb") as stream:
        result = subprocess.run(cmd, cwd=ROOT, env=dict(os.environ, **env), stdout=stream, stderr=subprocess.STDOUT)
    data = log.read_bytes()
    meta = dict(command=shlex.join(["env", *(f"{k}={v}" for k, v in env.items()), *cmd]),
                started_at=start, wall_seconds=time.perf_counter()-t0, exit_code=result.returncode,
                log_sha256=hashlib.sha256(data).hexdigest(), log_tail=data.decode(errors="replace").splitlines()[-12:],
                product_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip())
    write(target, meta)
    print(concept, batch, seed, split, result.returncode, flush=True)
    if result.returncode:
        raise RuntimeError(str(meta["log_tail"]))


def freeze(runs):
    panels = {}
    for concept in CONCEPTS:
        baseline = score_rows(runs, concept, "baseline", "dev")
        single = {s: gates(baseline, score_rows(runs, concept, s, "dev")) for s in ("batch16", "tuned")}
        survivors = [s for s, outcome in single.items() if outcome["passed"]]
        combinations = {}
        eligible = list(survivors)
        if len(survivors) == 2:
            paired = gates(baseline, score_rows(runs, concept, "batch16-tuned", "dev"))
            combinations["batch16-tuned"] = paired
            if paired["passed"]:
                eligible.append("batch16-tuned")
        gains = dict(**single, **combinations)
        winner = max(eligible, key=lambda s: gains[s]["gain"]) if eligible else None
        means = [mean(r["metrics"]["margin"] for r in score_rows(runs, concept, s, "dev"))
                 for s in ("baseline", *single)]
        sd_base = stdev(r["metrics"]["margin"] for r in baseline)
        panels[concept] = dict(single=single, combinations=combinations, winner=winner,
                               sd_base=sd_base, saturated=max(means)-min(means) <= sd_base)
    # Cross-concept transfer tests the primary development choice unchanged as a
    # method; each secondary RAW already froze its scalar on secondary development.
    if all(panels[c]["saturated"] for c in CONCEPTS):
        write(runs / "saturation.json", panels)
        raise RuntimeError("all development margins within baseline SD on both concepts; see A6 section 13")
    primary = panels["concision"]["winner"]
    cells = list(dict.fromkeys(["baseline", *([primary] if primary else []),
                               *(["batch16", "tuned"] if primary == "batch16-tuned" else [])]))
    panels["concision"]["confirm"] = cells
    panels["uncertainty"]["confirm"] = list(dict.fromkeys(cells + ([panels["uncertainty"]["winner"]] if panels["uncertainty"]["winner"] else [])))
    for concept in CONCEPTS:
        panel = panels[concept]
        panel["descriptive"] = None
        if panel["winner"] is None:
            # A6 registered this fallback before opening held-out outputs.
            # It supplies a paired comparison for a failed development search.
            # The development rejection is binding regardless of test scores.
            candidate = max(("batch16", "tuned"), key=lambda slug: panel["single"][slug]["gain"])
            panel["descriptive"] = candidate
            panel["confirm"] = list(dict.fromkeys([*panel["confirm"], candidate]))
    alphas = {}
    for concept in CONCEPTS:
        alphas[concept] = {s: [r["alpha"] for r in score_rows(runs, concept, s, "dev")]
                           for s in panels[concept]["confirm"]}
    path = runs / "frozen.json"
    plan = dict(panels=panels, alphas=alphas)
    if path.exists() and json.loads(path.read_text()) != plan:
        raise ValueError("selection changed after freezing")
    write(path, plan)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("dev", "freeze", "test"))
    parser.add_argument("runs", type=Path)
    args = parser.parse_args()
    runs = args.runs.resolve()
    if args.action == "freeze":
        freeze(runs)
        return
    plan = json.loads((runs / "frozen.json").read_text()) if args.action == "test" else None
    for concept in CONCEPTS:
        batches = [8, 16] if plan is None else sorted({CELLS[s][0] for s in plan["panels"][concept]["confirm"]})
        for batch in batches:
            for seed in SEEDS:
                launch(runs, concept, batch, seed, args.action)


if __name__ == "__main__":
    main()
