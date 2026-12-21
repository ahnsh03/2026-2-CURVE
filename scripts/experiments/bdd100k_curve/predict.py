"""GPU-only image scoring. No annotation archive or validation targets mounted."""

import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from bddio import (
    ROOT,
    C,
    D,
    F,
    M,
    Pictures,
    check,
    decode,
    digest,
    read,
    save,
    seal,
    sha,
    verify,
)
from torch.utils.data import DataLoader, Subset

from camera_semantic_perception.geometry import letterbox_bgr
from common.bridge import load_target_model
from quality_estimation.compact_environment import RAW_COLUMNS
from quality_estimation.gp22_features import COLUMNS, GP22Features
from quality_estimation.selected_region_features import extract_selected_features
from quality_estimation.spatial_features import SpatialProfile


class Original(Pictures):
    def __getitem__(self, i):
        if self.fp is None:
            self.fp = open(D / (self.split + ".jpgs"), "rb")
        row = self.entries[i]
        self.fp.seek(int(row["offset"]))
        b = self.fp.read(int(row["size"]))
        check(digest(b) == row["sha256"], "image hash mismatch")
        bgr = decode(b)
        features = extract_selected_features(
            cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), None, PROFILE, RAW_COLUMNS
        )
        return letterbox_bgr(bgr)[0], np.asarray(features)


def binary_features(extractor, x, drive, lane):
    # Mathematical embedding into the existing reducer: only background and lane
    # have non-zero probability. Neither absent class is passed to the BDD GP.
    mark = torch.cat([lane, torch.full_like(lane, -torch.inf)], 1)
    xx = extractor(x, drive, mark)
    check((xx[:, 12:14] == 0).all(), "absent class detected")
    return xx[:, [j for j in range(len(COLUMNS)) if j not in (12, 13)]]


@torch.inference_mode()
def predict(net, ds, split, model_sha, morai=False):
    start = time.monotonic()
    cols = list(COLUMNS) if morai else read(C / "experiment.json")["features"]
    expected = (
        list(COLUMNS)
        if morai
        else [n for n in COLUMNS if n not in ("near.log_stop", "near.yellow")]
    )
    check(cols == expected, "features differ")
    dest = F / split
    dest.mkdir(exist_ok=True)
    extractor = GP22Features(PROFILE, "cuda")
    full_key = digest(
        "".join(
            [
                model_sha,
                sha(C / "experiment.json"),
                sha(D / (ds.split + ".csv")),
                sha(Path(__file__)),
                sha(ROOT / "src/quality_estimation/gp22_features.py"),
            ]
        ).encode()
    )
    paths = []
    start_ix = 0
    for i in range(0, len(ds), 512):
        out = dest / f"{i:05d}.npz"
        if not out.exists():
            break
        with np.load(out) as z:
            check(
                z["key"] == full_key and np.array_equal(z["ids"], ds.ids[i : i + 512]),
                "partial run drift",
            )
        paths.append(out)
        start_ix = i + 512
    if start_ix < len(ds):
        batches = DataLoader(
            Subset(ds, range(start_ix, len(ds))),
            batch_size=8,
            num_workers=3,
            pin_memory=True,
            multiprocessing_context="fork",
            prefetch_factor=2,
        )
        offset = start_ix
        accum = []
        for batch in batches:
            if morai:
                x, env = batch
                x = x.cuda(non_blocking=True)
            else:
                x = (
                    batch.cuda(non_blocking=True)
                    .permute(0, 3, 1, 2)
                    .float()
                    .mul_(1 / 255)
                )
            drive, lane = net(x)
            z = lane[:, :, 12:372]
            check(z.shape[1] == (4 if morai else 2), "unexpected marking classes")
            prob = z.softmax(1)[:, 1:3].sum(1)
            if morai:
                # Adding two float32 softmax outputs can exceed one by an ulp.
                excess = prob.amax() - 1
                check(excess <= 4 * torch.finfo(prob.dtype).eps, "invalid probability")
                if excess > 0:
                    print("roundoff", float(excess), int((prob > 1).sum()))
                prob.clamp_max_(1.0)
            mask = z.argmax(1)
            mask = (mask == 1) | (mask == 2)
            entropy = -(
                torch.special.xlogy(prob, prob)
                + torch.special.xlogy(1 - prob, 1 - prob)
            ).mean((1, 2))
            features = (
                extractor(x, drive, lane)
                if morai
                else binary_features(extractor, x, drive, lane)
            )
            single = dict(
                x=features,
                entropy=entropy.cpu().numpy(),
                masks=np.packbits(mask.cpu().numpy().reshape(len(x), -1), axis=1),
            )
            if morai:
                single["env"] = env.numpy()
            if ds.split in ("dev", "qa"):
                single["drive"] = np.packbits(
                    (drive[:, 1, 12:372] > drive[:, 0, 12:372])
                    .cpu()
                    .numpy()
                    .reshape(len(x), -1),
                    axis=1,
                )
            accum.append(single)
            if len(accum) == 64 or offset + len(accum) * 8 >= len(ds):
                arrays = {k: np.concatenate([q[k] for q in accum]) for k in single}
                for label, values in arrays.items():
                    check(np.isfinite(values).all(), f"nonfinite {label} at {offset}")
                end = offset + len(arrays["x"])
                out = dest / f"{offset:05d}.npz"
                save(
                    out,
                    key=full_key,
                    ids=ds.ids[offset:end],
                    columns=cols,
                    model_sha=model_sha,
                    **arrays,
                )
                paths.append(out)
                offset = end
                accum = []
                print(
                    split, end, len(ds), round(time.monotonic() - start, 1), flush=True
                )
        check(offset == len(ds), "incomplete output")
    seal(
        C / (split + ".done"),
        paths,
        model_sha=model_sha,
        cache_key=full_key,
        count=len(ds),
    )


def main(morai):
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    if morai:
        cp = ROOT / "models/perception/m-v6-cumulative-gp3-20261208/checkpoint.pt"
        key = read(C / "experiment.json")["morai"]
    else:
        cp = M / "BDD-B0-s15000.pt"
        key = verify(C / "trained.done")["model_sha"]
    check(sha(cp) == key, "perception identity")
    net = load_target_model(cp, "cuda", weights="model").model
    if morai:
        predict(net, Original("val"), "transfer", key, True)
    else:
        for role in ("qa", "dev", "gp", "val"):
            predict(net, Pictures(role), role, key)


PROFILE = SpatialProfile.load()
if __name__ == "__main__":
    main("--transfer" in sys.argv)
