"""Resolve CURVE study names without rewriting archived IDs, paths or hashes."""

import argparse
import csv
import io
import re
from pathlib import Path

INDEX = Path(__file__).resolve().parents[1] / "docs/experiments/study-index"
FAMILIES = {
    "20480-MV6": ("B-ASMC / 20K-NEW", 18000),
    "15000-30M": ("B0 / 15K-NEW", 10000),
    "15000-30M-POOL-B20K-S15K": ("B0 / 15K-POOL", 15000),
}
BASELINES = {"20480-MV6-BASE": "B-ASMC", "15000-30M-BASE": "B0"}
EXTRA = {
    "fromGP3-GP-R4": "GP3→GP4",
    "fromGP3-RD-R4": "GP3→무작위 대조",
    "OWN-fromRD3-RD-R4": "RD3→RD4",
}


def display_name(record_id: str) -> str:
    """Return an unambiguous label for a weights or independent-review row."""
    for suffix in ("selector", "calibration"):
        if record_id.endswith("-" + suffix):
            return display_name(record_id.removesuffix("-" + suffix)) + " / GP " + suffix
    if record_id in BASELINES:
        return BASELINES[record_id]

    # The pool study shares the 15000-30M prefix with the earlier study.
    prefix = max((p for p in FAMILIES if record_id.startswith(p + "-")), key=len, default=None)
    if not prefix:
        raise ValueError(record_id)
    family, final_step = FAMILIES[prefix]
    key = record_id.removeprefix(prefix + "-")
    if key.startswith("EXTRA-TN10K-") and key.endswith("-s15000"):
        branch = key.removeprefix("EXTRA-TN10K-").removesuffix("-s15000")
        return f"{family} / TN10K / {EXTRA[branch]}"
    if prefix.endswith("-S15K"):
        key = "CUM-" + key
    match = re.fullmatch(r"(IND|CUM|REPLAY)-(RD|OLS|RF|GP)-(R[1-4])(?:-s(\d+))?", key)
    if not match:
        raise ValueError(record_id)
    design, method, round_id, step = match.groups()
    name = f"{family} / {design} / {method}-{round_id}"
    if step is None:
        if design != "IND":
            raise ValueError(record_id)
        return name + " / review"
    if design == "REPLAY" or int(step) != final_step:
        name += f" / s{step}"
    return name


def rows(filename):
    with (INDEX / filename).open(encoding="utf-8", newline="") as source:
        yield from csv.DictReader(source)


def catalog():
    records = {}
    for row in rows("weights.csv"):
        key = row["artifact_id"]
        if key in records:
            raise ValueError(f"Duplicate ID {key}")
        records[key] = row
    for row in rows("independent-review.csv"):
        if row["result_id"] in records:
            raise ValueError(f"Duplicate ID {row['result_id']}")
        if records[row["scored_model_id"]]["kind"] != "perception":
            raise ValueError(row["result_id"])
        records[row["result_id"]] = {"kind": "review", **row}
    for row in rows("perception-iou.csv"):
        model = records[row["model_id"]]
        if model["kind"] != "perception" or model["sha256"] != row["checkpoint_sha256"]:
            raise ValueError(row["model_id"])
    names = {display_name(key): key for key in records}
    if len(names) != len(records):
        raise ValueError("Ambiguous study name")
    return names, records


def render(names, records):
    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(("name", "kind", "record_id"))
    for name, key in names.items():
        writer.writerow((name, records[key]["kind"], key))
    return output.getvalue()


def normalize_query(query):
    """Expand legacy names and compact CUM references. Never infer a missing family."""
    if query.lower() in {"m-v6", "m v6"}:
        return "B-ASMC"
    query = query.replace("20K-MV6", "20K-NEW")
    short_form = re.fullmatch(r"(20K-NEW|15K-NEW|15K-POOL) (RD|OLS|RF|GP)([1-3])", query)
    if short_form:
        group, arm, number = short_form.groups()
        query = f"{group} / CUM / {arm}-R{number}"
    for family, _ in FAMILIES.values():
        short = family.split(" / ")[1]
        if query.startswith(short + " / "):
            return family + query[len(short):]
    return query


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("query", nargs="?", help="full display name or archived record ID")
    mode.add_argument("--check", action="store_true", help="verify the name index and IoU references")
    mode.add_argument("--write", action="store_true", help="regenerate only names.csv")
    args = parser.parse_args()
    names, records = catalog()
    path = INDEX / "names.csv"
    if args.query:
        query = normalize_query(args.query)
        key = names.get(query, query)
        if key not in records:
            parser.error("Use a full name or record ID from docs/experiments/study-index/names.csv")
        print(display_name(key))
        for field, value in records[key].items():
            print(f"{field}={value}")
        return
    expected = render(names, records)
    if args.write:
        path.write_text(expected, encoding="utf-8")
    elif path.read_text(encoding="utf-8") != expected:
        parser.error("Stale names.csv. Run scripts/study_names.py --write and review the diff.")
    print(f"Verified {len(names)} study names.")


if __name__ == "__main__":
    main()
