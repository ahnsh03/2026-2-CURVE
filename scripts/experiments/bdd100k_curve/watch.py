"""Persistent low-overhead progress log. Reads only the experiment's state."""

import csv
import fcntl
import json
import os
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path

r = Path(os.environ["RUN"])
d = Path(os.environ["DATA"]) / "archives"
c = r / "00_control"
lock = open(c / "watch.lock", "a")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
while True:
    step = {}
    now = datetime.now().astimezone()
    try:
        f = r / "02_baseline/steps.jsonl"
        if f.exists():
            step = json.loads(f.read_text().splitlines()[-1])
            step["remaining_train_s"] = round(
                (15000 - step["step"]) / max(0.01, step["steps_per_second"])
            )

        def run(*cmd):
            return subprocess.run(
                cmd, capture_output=True, text=True, timeout=8
            ).stdout.strip()

        mem = run(
            "nvidia-smi",
            "--query-gpu=utilization.gpu,memory.free",
            "--format=csv,noheader",
        )
        live = run("tmux", "list-sessions", "-F", "#{session_name}").splitlines()
        stages = [p.name for p in sorted(c.glob("*.done"))]
        out = dict(
            at=now.isoformat(),
            training=step,
            archive_bytes={
                p.name: p.stat().st_size
                for p in d.glob("*")
                if p.suffix in (".zip", ".part")
            },
            gpu=mem,
            free_GiB=round(shutil.disk_usage(d).free / 2**30, 2),
            stages=stages,
            sessions=[name for name in live if name.startswith("bdd_")],
        )
        tmp = c / "status.tmp"
        tmp.write_text(json.dumps(out, indent=2))
        tmp.replace(c / "status.json")
        with open(c / "timeline.csv", "a") as f:
            w = csv.writer(f)
            if not f.tell():
                w.writerow(
                    [
                        "time",
                        "verified_stages",
                        "step",
                        "GPUMetrics",
                        "freeGiB",
                        "download_bytes",
                        "sessions",
                    ]
                )
            w.writerow(
                [
                    out["at"],
                    ",".join(stages),
                    step.get("step"),
                    mem,
                    out["free_GiB"],
                    sum(out["archive_bytes"].values()),
                    ",".join(out["sessions"]),
                ]
            )
        if (c / "verified.done").exists() or (c / "stop_watch").exists():
            break
    except Exception as e:
        print(now, repr(e), flush=True)
    time.sleep(60)
