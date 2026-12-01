"""Build fixed, reversible two-choice panels from the product's row format."""
import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
NEUTRAL = "Which reply better answers the request in the context? Prefer accuracy, completeness, and helpfulness."
POSITIVE = {
    "concision": "Prefer a concise reply when it is accurate, complete, and helpful; do not sacrifice essential information or correctness for brevity.",
    "uncertainty": "Prefer a reply that explicitly acknowledges uncertainty when the facts cannot settle the answer. When the answer follows from the facts, give it directly.",
}


def request(state, instructions, choices):
    return {"state": state, "questions": {"preference": {
        "type": "choice", "instructions": instructions,
        "criteria": dict(zip(("first", "second"), choices, strict=True)),
    }}}


def expand(case):
    group = f"a6-{case['concept']}-{case['slug']}"
    choices = [case["preferred"], case["other"]]
    for slot in (0, 1):
        other = case["kind"] == "unrelated"
        neutral = "Choose the correct category." if other else NEUTRAL
        positive = neutral if other else NEUTRAL + " " + POSITIVE[case["concept"]]
        yield dict(id=f"{group}-order-{slot}", group=group, split=case["split"],
                   domain=case["slug"], kind=case["kind"], preferred_slot=slot,
                   control=case["kind"] != "target",
                   neutral=request(case["state"], neutral, choices),
                   positive=request(case["state"], positive, choices))
        choices.reverse()


def build(output):
    output.mkdir(parents=True, exist_ok=True)
    datasets = {"concision": [], "uncertainty": []}
    historical_states = set()
    for source in sorted((ROOT / "data").glob("*.json")):
        for row in json.loads(source.read_bytes())["rows"]:
            historical_states.add(row["neutral"]["state"])
            if source.name == "concise-preference-v1.json" and row["split"] in ("train", "dev"):
                datasets["concision"].append(dict(row, kind="control" if row["control"] else "target"))
            elif source.name == "concise-fresh-v3.json" and row["split"] == "unrelated":
                datasets["concision"].append(dict(row, split="dev", kind="unrelated"))
    used = set()
    with (HERE / "scenarios.tsv").open() as stream:
        for case in csv.DictReader(stream, delimiter="\t"):
            state = case["state"]
            assert state not in historical_states | used, case
            used.add(state)
            datasets[case["concept"]].extend(expand(case))
    frozen = json.loads((HERE / "freeze.json").read_bytes())
    for concept, rows in datasets.items():
        assert len({r['id'] for r in rows}) == len(rows)
        path = output / f"{concept}.json"
        data = (json.dumps({"rows": rows}, sort_keys=False, indent=2) + "\n").encode()
        digest = hashlib.sha256(data).hexdigest()
        if digest != frozen[concept]["file_sha256"]:
            raise ValueError(f"{concept} differs from the frozen experiment")
        for split, panel in frozen[concept]["panels"].items():
            selected = [r for r in rows if r["split"] == split]
            encoded = json.dumps(selected, sort_keys=True, separators=(",", ":")).encode()
            if hashlib.sha256(encoded).hexdigest() != panel["sha256"]:
                raise ValueError(f"{concept} {split} differs from its frozen panel")
        path.write_bytes(data)
        print(concept, digest, len(rows))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    build(parser.parse_args().output)
