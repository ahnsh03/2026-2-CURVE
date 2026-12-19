"""Recover environment fields by sample ID. Never rewrite a sealed experiment."""
import argparse
import json
from pathlib import Path

import numpy as np
from archive import DOCS, PRIMARY, REPO, check, read, sha
from dataset import save_json
from environment_fields import CUT, checked_fields, fixed_path, fixed_rgb, from_rgb
from pool22 import config
from sources import EVAL


def write(path, **data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        # A partial migration can be resumed without replacing an earlier result.
        with np.load(path, allow_pickle=False) as z:
            check(set(z.files) == set(data), path)
            for key, value in data.items():
                check(np.array_equal(z[key], value), (path, key))
        return
    with path.open("xb") as stream:
        np.savez_compressed(stream, **data)


def prepare(outputs, rgb):
    """One shared environment row per fixed-test frame, independent of GP parent."""
    protocol = read(outputs / "b0_40m_rd_gp_30m_15k_20261209/locked/protocol.json")
    manifest = outputs / "range40_cumulative_15k_20261209/locked/fixed_test.jsonl"
    check(sha(manifest) == protocol["roles"]["fixed_test"]["sha256"], manifest)
    ids = np.array([json.loads(line)["id"] for line in manifest.read_text().splitlines()])
    check(len(ids) == 2160, manifest)
    fields = fixed_rgb(rgb, ids)
    archived = {}
    for path in sorted((outputs / "lane_gt_40m_20261209/gp").glob("*.npz")):
        with np.load(path) as z:
            for sid, cut in zip(z["ids"], z["review_threshold"], strict=True):
                check(sid not in archived, path)
                archived[sid] = cut
    check(set(ids) == set(archived), "fixed ID coverage")
    np.testing.assert_array_equal(fields["review_threshold"], [archived[sid] for sid in ids])
    path = fixed_path(outputs)
    write(path, ids=ids, **fields, source_sha256=sha(rgb), manifest_sha256=sha(manifest),
          environment_sha256=sha(PRIMARY / "environment/compact_state.npz"),
          policy_sha256=sha(PRIMARY / "policy.json"))
    print(path, len(ids), sha(path))
    return ids, fields


def candidate(folder, ids, parent):
    rec = read(folder / "complete.json")
    check(rec["n"] == len(ids) and rec["model"] == parent, folder)
    rows = []
    for off in range(0, len(ids), 128):
        path = folder / f"{off:05}.npz"
        check(sha(path) == rec["files"][path.name], path)
        with np.load(path) as z:
            check(str(z["parent"]) == parent, path)
            np.testing.assert_array_equal(ids[off:off + 128], z["ids"])
            rows.append(z["env"])
    return from_rgb(np.concatenate(rows))


def migrate(outputs, fixed_ids, fixed_fields):
    source = outputs / config()["run"]
    dest = fixed_path(outputs).parent
    seal = read(DOCS / "gp22-20261219/results/seal.json")
    report = {}
    for parent, role in EVAL.items():
        for panel in (role, "fixed_test"):
            name = f"{parent}/{panel}.npz"
            path = source / name
            check(sha(path) == seal["files"][name], path)
            with np.load(path) as z:
                data = dict(z)
            ids = data["ids"]
            group = data.pop("group")
            if panel == "fixed_test":
                np.testing.assert_array_equal(ids, fixed_ids)
                fields = fixed_fields
            else:
                folder = outputs / "quality_inputs_20261219/features" / f"{parent}-{role}"
                fields = candidate(folder, ids, str(data["parent"]))
                np.testing.assert_array_equal(group, fields["review_group"])
            np.testing.assert_array_equal(CUT[group], fields["review_threshold"])
            checked_fields(fields, ids)
            write(dest / name, **data, **fields)
            report[name] = dict(source_sha256=seal["files"][name], sha256=sha(dest / name),
                                rows=len(ids), changed_group=int(sum(group != fields["review_group"])),
                                changed_threshold=0, ood=int(fields["environment_ood"].sum()))
            print(name, report[name]["rows"], report[name]["changed_group"], flush=True)
    receipt = dest / "migration.json"
    if receipt.exists():
        check(read(receipt) == report, receipt)
    else:
        save_json(receipt, report)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs", type=Path, default=REPO.parent / "outputs")
    parser.add_argument("--fixed-rgb", type=Path, required=True, help="ID-keyed RGB statistics NPZ")
    parser.add_argument("--migrate", action="store_true", help="Also copy the sealed GP22 panels")
    args = parser.parse_args(argv)
    ids, fields = prepare(args.outputs, args.fixed_rgb)
    if args.migrate:
        migrate(args.outputs, ids, fields)


if __name__ == "__main__":
    main()
