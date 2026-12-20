"""Publish the completion marker only after data, independent references and loss checks agree."""

import argparse
from collections import Counter
from pathlib import Path
import shutil
from archive_input import ROLES, check, read, sha
from build import write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("work", type=Path)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    work, root = args.work, args.root
    data = read(root / "dataset.json")
    version = sha(root / "protocol.json")
    digests = data.pop("sha256")
    check(
        data == read(work / "audit.json") and data["protocol"] == version,
        "audit version",
    )
    check(len(digests) == data["shards"], "shard count")
    expected = dict(zip(ROLES, [26001, 468, 1912, 1000, 2160, 15000]))
    check(
        {k: v["all"]["frames"] for k, v in data["roles"].items()} == expected,
        "role sizes",
    )
    for name, digest in digests.items():
        check(sha(root / name) == digest, name)
    comparison = read(work / "reference.json")
    check(
        len({item["id"] for item in comparison}) == len(comparison),
        "reference duplicate",
    )
    counts = Counter(row["role"] for row in comparison)
    check(
        all(counts[key] >= 12 for key in ROLES) and counts["B0"] == 36,
        "reference coverage",
    )
    check(any(m["corrected"] for m in comparison), "missing corrected reference")
    tests = read(work / "gpu.json")
    check(tests["protocol"] == version and tests["optimizer_steps"] == 0, "GPU version")
    check([t["shape"][1] for t in tests["tests"]] == [4, 5], "GPU heads")
    for m in tests["tests"]:
        check(
            m["ignored_max_abs_gradient"] == m["ignored_logit_loss_difference"] == 0
            and m["false_lane_loss_increase"] > 0
            and m["checkpoint_roundtrip"]
            and min(m["pixels"]) > 0,
            "GPU support",
        )
    recipe = root / "recipe"
    recipe.mkdir(exist_ok=True)
    for name, digest in read(root / "protocol.json")["files"].items():
        p = Path(__file__).with_name(name)
        check(sha(p) == digest, name)
        if not (recipe / name).exists():
            shutil.copyfile(p, recipe / name)
        check(sha(recipe / name) == digest, name)
    evidence = [
        "gpu.json",
        "reference.json",
        "audit.json",
        "support.csv",
        "pilot.json",
        "preview/verified.json",
    ]
    write_json(
        root / "verification.json",
        dict(
            protocol=version,
            audited_shards=len(digests),
            reference_counts=dict(counts),
            evidence={name: sha(work / name) for name in evidence},
        ),
    )
    digest = sha(root / "dataset.json")
    temp = root / "_SUCCESS.tmp"
    temp.write_text(digest + "\n")
    temp.replace(root / "_SUCCESS")
    print(data["frames"], "frames", len(digests), "shards", digest)


if __name__ == "__main__":
    main()
