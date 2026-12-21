"""Cold replay of compact GP/logistic controls and review tables from existing inputs."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile

from bddio import R, check, readrows, rows, seal, sha, verify
from review_replay import compare

A = R / "24_report"
RUNNERS = (
    "review_compact",
    "compact_check",
    "compact_diagnostics",
    "compact_ledger",
    "compact_groups",
)
BASES = (
    "00_control",
    "01_dataset",
    "02_baseline",
    "11_role",
    "12_stage",
    "13_medium",
    "14_review",
    "15_reliability",
    "16_omissions",
    "17_context",
    "18_shift",
    "19_transfer",
    "20_alarms",
    "21_acquisition",
    "22_spatial",
    "25_weather",
    "26_source",
    "27_features",
)
HERE = Path(__file__).resolve().parent


def main():
    controls = [
        A / name
        for name in ("compact.done", "matched.done", "ledger.done", "groups.done")
    ]
    for p in controls:
        verify(p)
    record = A / "control_replay.done"
    if record.exists():
        print(verify(record)["files"], "verified output files")
        return
    with tempfile.TemporaryDirectory(prefix="curve-bdd-check-") as folder:
        base = Path(folder)
        for name in BASES:
            (base / name).symlink_to(
                (R / name).resolve(strict=True), target_is_directory=True
            )
        check(
            not (base / "28_compact").exists() and not (base / "24_report").exists(),
            "unexpected prior results",
        )
        for title in RUNNERS:
            subprocess.run(
                [sys.executable, str(HERE / (title + ".py"))],
                cwd=base,
                env=dict(os.environ, RUN=str(base), PYTHONDONTWRITEBYTECODE="1"),
                check=True,
            )
        audit = []
        for name in ("28_compact", "24_report"):
            for candidate in sorted((base / name).rglob("*")):
                if not candidate.is_file() or candidate.suffix == ".done":
                    continue
                relative = candidate.relative_to(base)
                original = R / relative
                comparison = compare(original, candidate)
                audit.append(
                    dict(
                        path=relative.as_posix(),
                        comparison=comparison,
                        original_sha=sha(original),
                        replay_sha=sha(candidate),
                    )
                )
        check(
            len(list((base / "28_compact" / "draws").glob("*.csv"))) == 103,
            "missing fit draws",
        )
        check(
            len(readrows(base / "24_report" / "public_full_review.csv")) == 10000,
            "incomplete public table",
        )
        check(
            len(readrows(base / "24_report" / "b0_full_review.csv")) == 10000,
            "incomplete B0 table",
        )
        check(len(audit) > 120, "incomplete comparisons")
        dest = A / "control_replay.csv"
        rows(dest, audit)
        n = sum(t["comparison"] == "sha256" for t in audit)
        seal(record, [dest, *controls], files=len(audit), exact=n, run_modes=RUNNERS)
        print("checked", len(audit), "identical hashes", n, flush=True)


if __name__ == "__main__":
    main()
