"""Audit paired B0 camera observations, side-label changes and session time evidence."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import zipfile

from archive_input import check, read, sha
from build import write_json
from side_radius import PARTS, RULE, SIDES

INITIAL_SUNNY = {
    "kcity_drive_001",
    "kcity_drive_002",
    "kcity_drive_003",
    "kcity_auto_sunny_003",
}
HOURS = {"11am": 11, "1pm": 13, "3pm": 15, "5pm": 17}


def condition(session):
    # Historical Sunny group. Never infer simulation time from the wall clock.
    if session in INITIAL_SUNNY:
        return "Sunny", None, "unknown"
    match = re.search(
        r"_comp_sample_(sunny|foggy)_sim(11am|1pm|3pm|5pm|_unknown)_wheel$", session
    )
    check(match, "unexpected session")
    weather, time = match.groups()
    if time == "_unknown":
        check(weather == "sunny", "unexpected estimated session")
        return "Sunny", None, "estimated_13"
    return weather.title(), HOURS[time], "recorded"


def collect(parent, dest, work):
    proto = read(dest / "protocol.json")
    check(
        proto["side_rule"] == RULE
        and sha(parent / "dataset.json") == proto["parent_dataset"],
        "parent",
    )
    sides = {k: Counter() for k in SIDES}
    times, weather, views, captures, groups = (
        Counter(),
        Counter(),
        Counter(),
        Counter(),
        Counter(),
    )
    candidates = []
    for name in read(parent / "dataset.json")["sha256"]:
        if not name.startswith("B0/"):
            continue
        with zipfile.ZipFile(parent / name) as src, zipfile.ZipFile(dest / name) as z:
            old = map(json.loads, src.read("frames.jsonl").splitlines())
            rows = map(json.loads, z.read("frames.jsonl").splitlines())
            for before, row in zip(old, rows, strict=True):
                view, session, idx = row["view"], row["session"], row["index"]
                check(
                    idx == len(candidates) and row["id"] == before["id"], "B0 sequence"
                )
                key, camera, frame = row["id"].split("/")
                check(key == session and camera == view, "camera")
                captures[(session, frame, view)] += 1
                group, hour, source = condition(session)
                times[f"{group}_{hour if hour else source}"] += 1
                weather[group] += 1
                groups[source] += 1
                views[view] += 1
                candidates.append(
                    dict(
                        role="B0",
                        id=row["id"],
                        index=idx,
                        position=idx,
                        rgb_sha=row["rgb_sha"],
                        weather=group,
                        hour=hour,
                        time_source=source,
                    )
                )
                if view == "front":
                    check(row == before, "front metadata")
                    for suffix in PARTS:
                        member = row["member"] + "." + suffix
                        check(src.read(member) == z.read(member), "front pixel drift")
                    continue
                stats = row["distance_audit"]
                check(stats["old"] == sum(before["train"][1:5]), "original markings")
                check(stats["radial"] == sum(row["train"][1:5]), "radius markings")
                check(stats["box_outside"] == stats["box"] - stats["radial"], "box")
                check(
                    stats["near_missed"] <= stats["restored"]
                    and stats["near"] <= stats["radial"],
                    "near",
                )
                sides[view].update(stats)
                sides[view].update(
                    frames=1, frames_with_near_missed=int(stats["near_missed"] > 0)
                )
    check(
        len(candidates) == 26001
        and views == {"front": 8667, "left": 8667, "right": 8667},
        "views",
    )
    check(
        len(captures) == 26001
        and all(captures[s, n, v] == 1 for s, n, _ in captures for v in views),
        "triplets",
    )
    strict = [r for r in candidates if r["hour"] is not None and 11 <= r["hour"] <= 17]
    check(
        len(strict) == 9933 and weather == {"Sunny": 20628, "Foggy": 5373},
        "historical split",
    )
    for filename, selected in (("b0_same", candidates), ("recorded_11_17", strict)):
        (work / f"{filename}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in selected)
        )
    sides["both"] = sides["left"] + sides["right"]
    write_json(
        work / "radius_summary.json",
        dict(
            protocol_sha256=sha(dest / "protocol.json"),
            parent_dataset=proto["parent_dataset"],
            front_unchanged=views["front"],
            camera_triplets=8667,
            weather=weather,
            time_source=groups,
            by_weather_and_time=times,
            strict_frames=len(strict),
            native_marking_pixels=sides,
        ),
    )
    print(dict(sides["both"]), dict(times))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("parent", "destination", "work"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    collect(args.parent, args.destination, args.work)
