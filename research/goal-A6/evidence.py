"""Generate A6's one-receipt-per-seed ledger from the immutable run files."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform

from campaign import CELLS, CONCEPTS, SEEDS, gates, run_dir, score_rows
from parse_run import parse

THRESHOLD = ("Mean paired margin gain >= max(0.10 * baseline mean margin, sample SD of baseline margins), "
             ">=4/5 seed wins, flip gain >= baseline, consistency >= baseline - 1 scenario, "
             "collateral <= baseline + 1 row, ECE <= baseline + .01, bit-exact OFF and "
             "monotone 0/.5/1 in >=4/5 seeds.")


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if data.get("kind") != "native":
        if path.is_file() and json.loads(path.read_bytes()) == data:
            return
        path.write_text(json.dumps(data, sort_keys=True, indent=1, allow_nan=False) + "\n")
        return
    def compact(value):
        return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    fields = []
    for key, value in sorted(data.items()):
        if key == "metrics":
            items = []
            for name, metric in sorted(value.items()):
                raw = compact(metric)
                if name == "rows":
                    raw = "[\n      " + ",\n      ".join(map(compact, metric)) + "\n    ]"
                items.append("    " + compact(name) + ": " + raw)
            content = "{\n" + ",\n".join(items) + "\n  }"
        else:
            content = compact(value)
        fields.append("  " + compact(key) + ": " + content)
    path.write_text("{\n" + ",\n".join(fields) + "\n}\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs", type=Path)
    ap.add_argument("central", type=Path)
    # Record the central protocol in force before the run, independent of the
    # ever-changing SHA of the checkout receiving the resulting JSON files.
    ap.add_argument("--protocol-sha", required=True)
    ap.add_argument("--confirmation-protocol-sha", required=True)
    args = ap.parse_args()
    product = Path(__file__).resolve().parents[2]
    os.environ["A6_CORE_REPO"] = str(args.central.resolve())
    evidence = Path("docs/research/receipts/A6")
    freeze = json.loads((args.runs / "frozen.json").read_text())
    archive_path = evidence / "native-historical-glide-arm04-s7.json"
    archived = json.loads((args.central / archive_path).read_text())
    save(args.central / archive_path, archived)
    reference = str(archive_path)
    entries = [dict(id="A6-native-historical-glide-arm04", workstream="A6", pr=None,
                    head_sha=archived["product_commit"], paper=None,
                    claim="The original arm-04 RAW reproduces the published binary gain on the 16 development targets.",
                    verdict="partial", reproduced=dict(at_head="pass", on_main="n/a", seeds=[7],
                    metric="intended margin ON minus OFF", threshold="Binary intended flip gain 1.0 with exact OFF.",
                    values=dict(arm=archived["score"]["per_seed"]), receipt=reference, receipts={"native":[reference]}),
                    seat="lr_budget", admissibility="admissible", applications=["text-decisions"],
                    chain=dict(depends_on=[], superseded_by=None), variant=None, reassign=None, sources=[],
                    production_check="Separate current five-seed replication.", disposition="record",
                    pr_action="none", pr_action_approved=None, notes="Replayed saved historical export, no new updates.")]
    for concept in CONCEPTS:
        panel = freeze["panels"][concept]
        stages = {"s2": ["baseline", *panel["single"]], "s3": list(panel["combinations"]),
                  "s4": panel["confirm"]}
        for stage, slugs in stages.items():
            split = "test" if stage == "s4" else "dev"
            base = score_rows(args.runs, concept, "baseline", split)
            for slug in slugs:
                arm = f"{stage}-glide-{concept}-{slug}"
                batch, tuned = CELLS[slug]
                readings = score_rows(args.runs, concept, slug, split)
                result = None if slug == "baseline" else gates(base, readings)
                receipts, margins, commits, cli_failures = [], [], set(), []
                for seed in SEEDS:
                    root = run_dir(args.runs, concept, batch, seed)
                    run = json.loads((root / f"{split}-execution.json").read_text())
                    fit = json.loads((root / "dev-execution.json").read_text())
                    parsed = parse(product, root, split, tuned)
                    raw = (root / "raw-inference.pt").read_bytes()
                    if hashlib.sha256(raw).hexdigest() != parsed["raw_sha256"] or parsed["seed"] != seed:
                        raise ValueError("RAW or seed substitution")
                    relpath = evidence / f"native-{arm}-s{seed}.json"
                    receipts.append(str(relpath))
                    commits.add(run["product_commit"])
                    enriched = json.loads((root / f"{split}.json").read_text())
                    metrics = parsed["metrics"]
                    # Retain both native logits in each row. Other alpha probes
                    # and the order-averaging diagnostic only need aggregates.
                    metrics["order_audit_at_one"] = enriched["order_audit"]
                    live = root / f"live-{parsed['strength']:g}"
                    if stage == "s4" and (live / "product-cli.json").is_file():
                        cli = json.loads((live / "product-cli.json").read_text())
                        replay = json.loads((live / "v3-replay.json").read_text())
                        if replay["raw_sha256"] != parsed["raw_sha256"]:
                            raise ValueError("live RAW differs from held-out evidence")
                        metrics["live_check"] = dict(product_cli=cli, normalized_v3_replay=replay)
                        if cli["exit_code"] != 0:
                            cli_failures.append(dict(seed=seed, exit_code=cli["exit_code"], error=cli["tail"][-1]))
                    env = dict(host=platform.node(), device="cpu", packages=parsed.pop("runtime"))
                    receipt = dict(workstream="A6", kind="native", pr=None, pr_head_sha=None,
                                   test_file=None, junit=None,
                                   repo_sha=args.confirmation_protocol_sha if stage == "s4" else args.protocol_sha,
                                   product_repo="HyperGAN/glide-particle-sliders",
                                   arm=arm, seeds=[seed], training_seeds=[seed], gpus=[],
                                   env=env, split=split, **run, **parsed,
                                   training_command=fit["command"], training_product_commit=fit["product_commit"],
                                   notes="Fit once per concept, batch and seed. Split and alpha arms replay that RAW.")
                    save(args.central / relpath, receipt)
                    margins.extend(parsed["score"]["per_seed"])
                if len(commits) != 1:
                    raise ValueError("product source changed within arm")
                passed = (result["passed"] if result is not None else
                          all(r["off_exact"] for r in readings) and sum(r["monotone"] for r in readings) >= 4)
                finding = ("Reference panel has exact OFF and monotone margin." if slug == "baseline"
                           else "Candidate exceeds the matched reference on the registered numeric gates.")
                entries.append(dict(id="A6-native-" + arm, workstream="A6", pr=None, head_sha=commits.pop(),
                                    paper=None, claim=f"{concept}, {split}, {slug}: {finding}",
                                    verdict="proven" if passed else "not_reproduced",
                                    reproduced=dict(at_head="pass" if passed else "fail", on_main="n/a",
                                                    seeds=list(SEEDS), metric="intended margin ON minus OFF",
                                                    threshold=THRESHOLD, values=dict(arm=margins,
                                                    baseline=[r["metrics"]["margin"] for r in base]),
                                                    receipt=receipts[0], receipts={"native": receipts}),
                                    chain=dict(depends_on=[], superseded_by=None),
                                    seat="strength" if tuned else "lr_budget",
                                    admissibility="admissible_variant" if tuned else "admissible",
                                    variant=("Sweep saved RAW constant strengths under fixed development "
                                             "collateral and calibration limits." if tuned else None),
                                    applications=["text-decisions"], disposition="record",
                                    production_check="The product live-check must pass on any numerical winner.",
                                    reassign=None, pr_action="none", pr_action_approved=None,
                                    sources=["R7-224"] if tuned else [],
                                    decision=result, live_cli_failures=cli_failures,
                                    future_work=("Dispatch the shipped live-check using the normalized-v3 "
                                    "export backend and protocol." if cli_failures else None), notes=("Pre-registered scalar factor corresponds to R7-224's "
                                    "outside-boundary variant at 2c84b7ccc9ccbba500fe2459ef723acd612173cf."
                                    if tuned else "Product-native factor; numerical result is split-specific.")))
    dest = args.central / "docs/research/ledger/A6.jsonl"
    dest.write_text("".join(json.dumps(e, sort_keys=True, allow_nan=False) + "\n" for e in entries))
    save(args.central / evidence / "development-freeze.json", freeze)


if __name__ == "__main__":
    main()
