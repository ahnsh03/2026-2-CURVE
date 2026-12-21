"""Recheck saved stage digests, including the two alternate roots used in replay."""

import os
from pathlib import Path

from bddio import R, check, read, sha, temp, write

A = R / "24_report"
B = R / "23_replay"
REQUIRED = (
    B / "refit.done",
    B / "gpu.done",
    A / "ledger.done",
    A / "groups.done",
    A / "raw_inputs.done",
    A / "numeric.done",
    A / "label_support.done",
    A / "mask_support.done",
    A / "control_replay.done",
    R / "29_single" / "recount.done",
    R / "30_blind" / "checked.done",
)


def base(marker, rel):
    check(not rel.is_absolute() and ".." not in rel.parts, "not a run-local path")
    if marker.parent == B / "gpu":
        return marker.parent / rel.name
    if B / "refit" in marker.parents:
        return B / "refit" / rel
    return R / rel


def markers():
    copied = {R / f for f in read(B / "inputs.done")["sha256"]}
    for stage in sorted(R.iterdir()):
        if not stage.name[:2].isdigit() or not 13 <= int(stage.name[:2]) <= 30:
            continue
        for marker in sorted(stage.rglob("*.done")):
            # Copies of the input markers are hashed as files by inputs.done.
            # Their original relative paths belong to the original run.
            if B / "original" in marker.parents:
                continue
            if B / "refit" in marker.parents and marker in copied:
                continue
            yield marker


def run():
    check(all(p.is_file() for p in REQUIRED), "incomplete run")
    expected = {}
    controls = {}
    refs = 0
    for marker in markers():
        controls[marker] = sha(marker)
        for name, value in read(marker)["sha256"].items():
            path = base(marker, Path(name))
            check(expected.setdefault(path, value) == value, f"inconsistent {path}")
            refs += 1
    # Include root controls that had no parent, as well as all their data.
    for path, value in controls.items():
        check(expected.setdefault(path, value) == value, f"changed control {path}")
    total = 0
    lines = []
    for path, value in sorted(expected.items()):
        check(sha(path) == value, f"saved digest differs for {path}")
        total += path.stat().st_size
        lines.append(f"{value}  {path.relative_to(R).as_posix()}\n")
    dest = A / "artifacts.sha256"
    temp(dest).write_text("".join(lines), encoding="utf-8")
    os.replace(temp(dest), dest)
    summary = dict(
        controls=len(controls),
        references=refs,
        distinct_files=len(lines),
        bytes=total,
        manifest_sha256=sha(dest),
        scope="Existing stage 13-30 controls and their directly recorded dependencies. Replay inputs are bound by inputs.done. Excludes logs, original partial run, narrative and unsealed figures.",
    )
    write(A / "manifest.json", summary)
    print(summary)


if __name__ == "__main__":
    run()
