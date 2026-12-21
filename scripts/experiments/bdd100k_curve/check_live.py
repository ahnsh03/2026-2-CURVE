"""Replay 32 train QA frames through the deployed feature builder. No labels needed."""

import cv2
import numpy as np
import torch
from bddio import ROOT, C, D, check, decode, digest, readrows, sha, write
from metrics import load
from refit import MORAI_SHA, review

from camera_semantic_perception.geometry import letterbox_bgr
from common.bridge import load_target_model
from quality_estimation.compact_environment import RAW_COLUMNS
from quality_estimation.gp22_features import COLUMNS
from quality_estimation.review_features import ReviewFeatures


@torch.inference_mode()
def run():
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    cp = ROOT / "models/perception/m-v6-cumulative-gp3-20261208/checkpoint.pt"
    check(sha(cp) == MORAI_SHA, "perception identity")
    net = load_target_model(cp, "cuda", weights="model").model
    rt = review()
    columns = list(COLUMNS) + list(RAW_COLUMNS)
    encoder = ReviewFeatures(rt.profile, columns, "cuda", use_gp22=True)
    z = load("transfer_qa", ("x", "env", "masks"))
    frames = []
    rows = readrows(D / "qa.csv")
    with open(D / "qa.jpgs", "rb") as f:
        for i, r in enumerate(rows):
            f.seek(int(r["offset"]))
            b = f.read(int(r["size"]))
            check(digest(b) == r["sha256"] and z["ids"][i] == r["id"], "input")
            bgr = decode(b)
            x, g = letterbox_bgr(bgr)
            check(g.pad_ltrb == (0, 12, 0, 12), "wrong grid")
            frames.append(
                (x, dict(rgb=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), geometry=g))
            )
    allx = []
    for j in range(0, len(frames), 8):
        x, it = zip(*frames[j : j + 8])
        batch = torch.from_numpy(np.stack(x)).cuda()
        dr, lane = net(batch)
        pred = lane[:, :, 12:372].argmax(1).cpu().numpy()
        mask = np.packbits(np.isin(pred, [1, 2]).reshape(len(it), -1), axis=1)
        np.testing.assert_array_equal(z["masks"][j : j + 8], mask)
        allx.append(encoder(batch, dr, lane, it))
    xx = np.vstack(allx)
    np.testing.assert_allclose(
        xx, np.column_stack((z["x"], z["env"])), atol=1e-9, rtol=1e-9
    )
    p = rt.predict(xx[:, :22], xx[:, 22:])
    p2 = rt.predict(z["x"], z["env"])
    for key in [
        "estimated_iou",
        "review_threshold",
        "priority_percentile",
        "review_score",
        "environment_ood",
    ]:
        np.testing.assert_allclose(p[key], p2[key], atol=1e-9, rtol=1e-9)
    o = rt.select_with_features(z["ids"], p, len(xx), xx[:, :22])[0]
    o2 = rt.select_with_features(z["ids"], p2, len(xx), z["x"])[0]
    np.testing.assert_array_equal(o, o2)
    write(
        C / "live_parity.json",
        dict(
            n=len(xx),
            model_sha=MORAI_SHA,
            mask_pixels_equal=int(len(xx) * 640 * 360),
            max_feature_difference=float(abs(xx[:, :22] - z["x"]).max()),
            max_estimate_difference=float(
                abs(p["estimated_iou"] - p2["estimated_iou"]).max()
            ),
            max_priority_difference=float(
                abs(p["priority_percentile"] - p2["priority_percentile"]).max()
            ),
            same_order=True,
        ),
    )
    print("32 train QA images matched live feature extraction and ranking.")


if __name__ == "__main__":
    run()
