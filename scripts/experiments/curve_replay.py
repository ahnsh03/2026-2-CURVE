"""Run the two frozen December studies without relying on a checkout name."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile


def existing(path, *, file=False):
    if not path:
        raise ValueError("An input path is empty")
    resolved = Path(path).resolve(strict=True)
    if not (resolved.is_file() if file else resolved.is_dir()) or ".quarantine" in resolved.parts:
        raise ValueError(f"Invalid study input: {resolved}")
    return resolved


def verify(path, digest):
    source = existing(path, file=True)
    if hashlib.sha256(source.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Source differs from the locked study: {source}")


def prepare(args, scratch):
    repo = existing(os.environ["ML_REPO"])
    ws = existing(os.environ["ML_WS"])
    outputs = ws / "outputs"
    runs = existing(os.environ["ML_OUTPUT_ROOT"])
    previous = runs / "three-round-corrected-20261207"
    cache = os.environ["ML_MORAI_WORKBENCH_CACHE"]
    pilot = outputs / "pilot_20480_20261205/revalidation"
    study = outputs / "three_round_corrected_20261207"
    archive = existing(os.environ["ML_MORAI_ARCHIVE_ROOT"])
    existing(archive / "releases/ml-general-road-validation-v1/manifest.jsonl", file=True)
    locked = json.loads((study / "locked/sources.json").read_text())
    flags = ["docker", "run", "--rm", "--pull=never", "--network", "none", "--cap-drop=ALL",
             "--security-opt=no-new-privileges", "--shm-size=3g", "--user",
             f"{os.getuid()}:{os.getgid()}", "--gpus", "all"]

    def bind(path, target, *, writable=False, file=False):
        source = existing(path, file=file)
        print(f"{source} -> {target}", "rw" if writable else "ro")
        flags.extend(["--mount", f"type=bind,src={source},dst={target}" + ("" if writable else ",readonly")])

    def programs(folder, hashes):
        for name, digest in hashes.items():
            verify(folder / name, digest)
        # Both the original local material and its repository copy stay sealed.
        verify(repo / "scripts/experiments" / folder.name / "runtime.sh", hashes["runtime.sh"])

    programs(study, {**locked["execution_programs"], "runtime.sh": locked["runtime_sha256"]})
    bind(repo, "/repo")
    bind(os.environ.get("PERCEPTION_CKPT_ROOT") or ws / "checkpoints", "/checkpoints")
    bind(study, "/study")
    bind(pilot, "/pilot")
    bind(outputs / "junction_dash_audit_20261207", "/corrected")
    bind(archive, "/archive")
    # Later releases changed some sources. Overlay only those files from the
    # original commit after hash verification. Never change the working tree.
    for name, digest in locked["files"].items():
        if name.startswith("pilot/"):
            verify(pilot / name[6:], digest)
            continue
        path = existing(repo / name, file=True)
        path.relative_to(repo)
        if hashlib.sha256(path.read_bytes()).hexdigest() == digest:
            continue
        copy = scratch / path.relative_to(repo)
        copy.parent.mkdir(parents=True, exist_ok=True)
        copy.write_bytes(subprocess.check_output(["git", "-C", repo, "show", locked["repo_head"] + ":" + name]))
        verify(copy, digest)
        bind(copy, "/repo/" + name, file=True)

    pythonpath = "/repo/src:/repo/ros/src/data_collection/src:/repo/ros/src/camera_semantic_perception/src:/pilot"
    command = args.command
    if args.study == "cumulative":
        folder = outputs / "cumulative_corrected_20261208"
        programs(folder, json.loads((folder / "locked/execution_sources.json").read_text()))
        bind(folder, "/cumulative")
        bind(previous, "/storage")
        bind(runs / "cumulative-corrected-20261208", "/bank", writable=True)
        bind(previous / "new-cache", "/bank/new-cache")
        bind(cache, "/bank/replay-cache")
        pythonpath = "/cumulative:/study:" + pythonpath
        if command:
            if command[0] not in {"train", "pack", "score", "evaluate", "audit", "queue_runner"}:
                raise ValueError("Unknown cumulative job")
            command = ["python3", "-u", f"/cumulative/{command[0]}.py", *command[1:]]
    else:
        bind(previous, "/storage", writable=True)
        bind(cache, "/storage/replay-cache")
    for value in ["PYTHONPATH=" + pythonpath, "PYTHONDONTWRITEBYTECODE=1", "MPLCONFIGDIR=/tmp/mpl",
                  "OMP_NUM_THREADS=2", "OPENBLAS_NUM_THREADS=2", "PYTHONUNBUFFERED=1"]:
        flags.extend(["-e", value])
    return [*flags, locked["image_id"], *command]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify inputs only. Do not call Docker.")
    parser.add_argument("study", choices=["independent", "cumulative"])
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not args.check and not args.command:
        parser.error("Pass a job or use --check before the study name.")
    try:
        with tempfile.TemporaryDirectory(prefix="curve-replay-") as directory:
            command = prepare(args, Path(directory))
            if args.check:
                print("Verified input paths and source hashes. Docker was not started.")
                return
            raise SystemExit(subprocess.call(command))
    except (OSError, KeyError, ValueError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
