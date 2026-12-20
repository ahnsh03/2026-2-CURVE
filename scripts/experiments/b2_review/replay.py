"""Replay original RGB timing through the real clip writer with both event policies."""

import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
from archive_input import check, read, sha
from build import write_json
from eval_pair import load_net
from infer import (
    GP,
    ID,
    LIVE,
    POLICY,
    RAW_COLUMNS,
    WORK,
    GP22Features,
    SpatialProfile,
    groups,
    load_gp,
)
from review_rules import WEIGHTS, order

from camera_semantic_perception.geometry import letterbox_bgr
from quality_estimation.event_monitor import EventOnlyMonitor
from quality_estimation.label_acquisition import PlannedLabelHistory
from quality_estimation.selected_region_features import extract_selected_features

INPUT = Path("/drives")


def schedule(rows):
    last = -np.inf
    next_at = 0.0
    latest = None
    for r in rows:
        t = r["sec"]
        if t - last >= 0.1:
            last = t
            latest = r
        if t >= next_at:
            yield latest
            next_at += 0.2


def extract(rows, net, features, profile):
    images, raw = [], []
    for r in rows:
        f = INPUT / r["file"]
        check(sha(f) == r["sha256"], "RGB")
        bgr = cv2.imread(str(f))
        images.append(letterbox_bgr(bgr)[0])
        raw.append(
            extract_selected_features(
                cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), None, profile, RAW_COLUMNS
            )
        )
    x = []
    for batch in torch.from_numpy(np.stack(images)).split(8):
        b = batch.cuda()
        x.append(features(b, *net(b)))
    return np.vstack(x), groups(np.vstack(raw))


def simulate(name, rows, gp, x, env, model, cal, audit, enable, folder):
    policy = dict(
        model,
        version="review-recording-policy-1",
        perception_checkpoint_sha256=ID["checkpoint_sha256"],
        bundle_manifest_sha256=sha(WORK / "candidate_policy.json"),
    )
    audit = dict(
        audit,
        information_gain_threshold_nats=model["info_p95"],
        perception_checkpoint_sha256=ID["checkpoint_sha256"],
        bundle_manifest_sha256=policy["bundle_manifest_sha256"],
    )
    context = dict(
        perception_identity=dict(checkpoint_sha256=ID["checkpoint_sha256"]),
        bundle_manifest_sha256=policy["bundle_manifest_sha256"],
    )
    monitor = EventOnlyMonitor(
        folder,
        context,
        policy,
        audit,
        POLICY,
        minimum_free_bytes=0,
        enable_gt_audit=enable,
    )
    history = PlannedLabelHistory(gp, maximum_pending=audit["pending_anchor_limit"])
    selected = list(schedule(rows))
    mean, cov = gp.predict(x, observation=False)
    score = order(np.arange(len(x)), mean, cal, WEIGHTS["all"], env["cut"])[1]
    sd = np.sqrt(cov[:, 0, 0].clip(min=0) + model["noise"])
    mu = mean[:, 0].clip(0, 1)
    lo, hi = np.clip(
        mu + np.array(read(GP / "calibration.json")["interval"])[:, None] * sd, 0, 1
    )
    next_at = 0.0
    trace = []
    points = {}

    def commit_pending():
        # A clip continuation carries the last accepted prediction, even between ticks.
        while item := monitor.next_label_commit():
            key = item["source_id"]
            check(key in points, "unknown recorded anchor")
            history.commit(key, points[key])
            monitor.label_commit_finished(
                key, dict(GT_labels_observed=False, changes_predictive_mean=False)
            )

    for r in rows:
        t = r["sec"]
        data = (INPUT / r["file"]).read_bytes()
        check(hashlib.sha256(data).hexdigest() == r["sha256"], "input bytes")
        monitor.observe(
            data,
            dict(
                received_utc=r["stamp"],
                ros_stamp_seconds=r["stamp"] // 10**9,
                ros_stamp_nanoseconds=r["stamp"] % 10**9,
            ),
            t,
        )
        monitor.tick(t)
        commit_pending()
        if t < next_at:
            continue
        next_at += 0.2
        i = len(trace)
        src = monitor.latest_frame()
        source = selected[i]
        digest = source["sha256"]
        check(src["metadata"]["received_utc"] == source["stamp"], "source timestamp")
        check(hashlib.sha256(src["data"]).hexdigest() == digest, "RGB schedule")
        points[src["source_id"]] = x[i]
        acq = history.preview(x[i])
        pred = dict(
            estimated_iou=float(mu[i]),
            quality_predictive_scale=float(sd[i]),
            interval90_lower=float(lo[i]),
            interval90_upper=float(hi[i]),
            error_task_scores=mean[i, 1:].clip(0, 1).tolist(),
            review_score=float(score[i]),
            effective_predicted_IoU_cutoff=float(env["cut"][i]),
            environment_ood=bool(env["ood"][i]),
            environment_cluster=int(env["cluster"][i]),
        )
        response = dict(
            context,
            source_id=src["source_id"],
            rgb_sha256=digest,
            prediction=pred,
            acquisition=acq,
        )
        ev = monitor.accept(response, src, t)
        if ev:
            check(ev["accepted"], "event storage")
        commit_pending()
        trace.append(
            dict(
                # The review tick can use an earlier retained RGB.
                sec=t,
                source_sec=source["sec"],
                source_stamp=source["stamp"],
                source_sha256=digest,
                group=int(env["group"][i]),
                cut=float(env["cut"][i]),
                mu=float(mu[i]),
                score=float(score[i]),
                info=acq["information_gain_nats"],
                active=monitor.failure_active,
                event=ev["event"]["reason"] if ev else "",
            )
        )
    check(
        not monitor.pending_commits and not monitor.recorder.stopped_reason, "recorder"
    )
    monitor.close()
    check(len(trace) == len(selected) == monitor.scored, "frame count")
    stored = 0
    for f in folder.glob("archive/events/*/frames.jsonl"):
        for line in f.read_text().splitlines():
            a = json.loads(line)
            check(sha(f.parent / a["image"]) == a["sha256"], "saved JPEG")
            stored += 1
    with (WORK / f"{name}-{int(enable)}.csv").open("w") as out:
        writer = csv.DictWriter(out, list(trace[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(trace)
    return dict(
        drive=name,
        audit_enabled=enable,
        inputs=len(rows),
        predictions=len(trace),
        max_score=float(score.max()),
        above=int((score >= model["entry_score"]).sum()),
        active=sum(r["active"] for r in trace),
        starts=monitor.failures,
        continuations=monitor.continuations,
        audits=monitor.audit_requests,
        clips=monitor.recorder.episodes,
        verified_jpegs=stored,
    )


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    net, digest = load_net(ID["recorded_id"])
    gp = load_gp()
    cal = np.load(GP / "GP_cal.npz")["mean"]
    model = read(WORK / "candidate_policy.json")
    check(digest == ID["checkpoint_sha256"] and model["identity"] == ID, "B2")
    audit = read(LIVE.parent / "exploration_policy.json")
    profile = SpatialProfile.load()
    features = GP22Features(profile, "cuda", marking_classes=ID["marking_classes"])
    results = []
    for name, rows in read(INPUT / "manifest.json").items():
        x, env = extract(list(schedule(rows)), net, features, profile)
        for enable in (False, True):
            with TemporaryDirectory() as temp:
                result = simulate(
                    name,
                    rows,
                    gp,
                    x,
                    env,
                    model,
                    cal,
                    audit,
                    enable,
                    Path(temp) / "monitor",
                )
            results.append(result)
            print(result)
    write_json(
        WORK / "drives.json",
        dict(
            manifest=sha(INPUT / "manifest.json"),
            policy=sha(WORK / "candidate_policy.json"),
            code=sha(Path(__file__)),
            results=results,
        ),
    )


if __name__ == "__main__":
    main()
