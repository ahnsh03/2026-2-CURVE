"""Rebuild a stratified subset independently from raw channels and check original RGB alignment."""

import hashlib
import time
import json
from pathlib import Path
import zipfile

import cv2
import numpy as np
from archive_input import ROLES, Study, check, options, read, stream
from masks import decode
from quality_estimation.rgb_encoding import jpeg_roundtrip_rgb


def projected_depth(cameras, view, depth, *, radial=False):
    # Independent reference via rigid-body rotations at float64, no cached ray coefficients.
    cam = cameras[view]
    front = cameras["front"]
    if view == "front":
        return depth.astype(float) * 100 / 255
    h, w = depth.shape
    f = 0.5 * w / np.tan(np.deg2rad(cam["h_fov"] * 0.5))
    pitch, yaw = np.deg2rad(cam["rpy"][1:])

    def rot(v):
        return cv2.Rodrigues(np.array(v, float))[0]

    axis = rot([0, np.deg2rad(front["rpy"][1]), 0])[:, 0]
    rotation = rot([0, 0, yaw]) @ rot([0, pitch, 0])
    z = depth.astype(float) * 100 / 255
    if radial:
        y, x = np.indices(depth.shape)
        points = np.stack([z, (w / 2 - x) * z / f, (h / 2 - y) * z / f])
        vehicle = rotation @ points.reshape(3, -1) + np.array(cam["xyz"])[:, None]
        return np.hypot(vehicle[0], vehicle[1]).reshape(depth.shape)
    matrix = axis @ rotation
    return z * (
        matrix[0]
        - matrix[1] * (np.arange(w) - 0.5 * w) / f
        - matrix[2] * (np.arange(h)[:, None] - 0.5 * h) / f
    ) + axis @ (np.array(cam["xyz"]) - front["xyz"])


def audit_row(study, root, i, item):
    r, s, d, b = item
    stem = study.rgb / r["role"] / f"{r['index'] // 128 * 128:05}"
    image = cv2.cvtColor(decode(b), cv2.COLOR_BGR2RGB)
    h = hashlib.sha256(np.asarray(image.shape, dtype=np.int64).tobytes())
    h.update(image)
    check(h.hexdigest() == r["pixel"], ("pixel ID", r["id"]))
    if "geometry" not in r:
        image = jpeg_roundtrip_rgb(image, 90)
    batch = np.load(stem.with_suffix(".x.npy"), mmap_mode="r")
    cached = batch[r["index"] % 128]
    check(read(stem.with_suffix(".json"))["ids"][r["index"] % 128] == r["id"], r["id"])
    rgb = np.full((384, 640, 3), 114, "u1")
    if r["view"] == "front":
        rgb[12:372] = cv2.resize(image, (640, 360), interpolation=cv2.INTER_AREA)
    else:
        rgb[:, 64:576] = cv2.resize(image, (512, 384), interpolation=cv2.INTER_AREA)
    check(
        np.array_equal(rgb, cached),
        ("RGB drift", r["id"], int(np.count_nonzero(rgb != cached))),
    )
    cam = read(study.source / "recipe/rig.json")["cameras"]
    depth = decode(d)
    from side_radius import RULE
    rule = read(root / "protocol.json").get("side_rule")
    check(rule in (None, RULE), "unexpected side range rule")
    z = projected_depth(cam, r["view"], depth, radial=rule == RULE)
    ev = (depth != 0) & (z > 0) & (z <= 30)
    sem = cv2.imdecode(np.frombuffer(s, np.uint8), cv2.IMREAD_COLOR)
    ref = np.zeros(ev.shape, np.uint8)
    for k, color in enumerate(
        [(255, 255, 255), (0, 255, 255), (0, 0, 255), (51, 127, 204)], 1
    ):
        ref[cv2.inRange(sem, color, color) != 0] = k
    ref[(ref != 0) & ~ev] = 255
    with zipfile.ZipFile(root / r["role"] / f"{i // 128 * 128:05}.zip") as archive:
        stem = f"{i % 128:03}"
        train = decode(archive.read(stem + ".train.png"))
        valid = decode(archive.read(stem + ".eval_valid.png")) > 0
    check(
        np.array_equal(ev, valid) and np.array_equal(ref, train),
        ("mask drift", r["id"]),
    )
    return dict(
        id=r["id"],
        view=r["view"],
        role=r["role"],
        pixels=ev.size,
        corrected="junction_dash_audit" in r["source_target"],
    )


def main():
    parser = options()
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    study = Study(args)
    report = []
    for role in ROLES:
        rows = study.rows(role)
        until = time.monotonic() + 300
        while (
            not (
                args.destination / role / f"{(len(rows) - 1) // 128 * 128:05}.json"
            ).exists()
            and time.monotonic() < until
        ):
            time.sleep(2)
        if role == "B0":
            indices = [p["index"] for p in read(args.work / "pilot.json")]
        else:
            indices = np.linspace(0, len(rows) - 1, 12, dtype=int).tolist()
        if role == "R1":
            indices.extend(
                [
                    i
                    for i, r in enumerate(rows)
                    if "junction_dash_audit" in r["source_target"]
                ][:6]
            )
            indices = sorted(set(indices))
        chosen = [rows[i] for i in indices]
        for j, item in enumerate(stream(args, chosen, rgb=True)):
            report.append(audit_row(study, args.destination, indices[j], item))
        print(
            role, len(indices), "RGB, semantic and projection checks passed", flush=True
        )
    (args.work / "reference.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
