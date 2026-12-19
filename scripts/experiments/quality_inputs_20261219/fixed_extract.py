"""Held-out route check. Recompute image-only features and verify packed masks, without GT."""

import argparse
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
from archive import check, sha
from extract_features import PROFILE, forward
from measurements import regions
from sources import FOUR, setup

from common.bridge import load_target_model


def extract(source, work):
    rows = source.rows("fixed_test")
    role = source.protocol["roles"]["fixed_test"]["sha256"]
    check(source.tn["roles_sha256"]["fixed_test"] == role and len(rows) == 2160, "fixed_test")
    dst = work / "features" / "fixed"
    dst.mkdir(exist_ok=True, parents=True)
    dev = regions(PROFILE, "cuda")
    for m in FOUR:
        path = dst / (m + ".npz")
        rec = source.verify(m)
        if path.exists():
            with np.load(path) as z:
                check(str(z["parent"]) == rec["parent"] and str(z["role"]) == role, path)
            continue
        model = load_target_model(
            source.root(m) / "models" / m / "checkpoint.pt", "cuda", weights="model"
        ).model.eval()
        new = []
        stats = []
        with ThreadPoolExecutor(2) as pool:
            for off in range(0, len(rows), 128):
                ids = [r["id"] for r in rows[off : off + 128]]
                rgb = source.rgb("fixed_test", off, ids)
                baseline = source.prediction(m, "fixed_test", off)
                with np.load(baseline) as z:
                    check(str(z["parent"]) == rec["parent"] and int(z["n"]) == len(ids), baseline)
                    ref = z["pred"]
                for j in range(0, len(ids), 8):

                    def apply(fast):
                        torch.backends.cudnn.deterministic = not fast
                        torch.backends.cudnn.allow_tf32 = fast
                        return forward(model, rgb[j : j + 8], dev, False, pool)

                    if off == 0 and j == 0:
                        fast = m == "B0"
                        batch = apply(fast)
                        if not np.array_equal(ref[:8], batch[2]):
                            fast = not fast
                            batch = apply(fast)
                        print(m, "tf32", fast, flush=True)
                    else:
                        batch = apply(fast)
                    values, names, pred, counts, _ = batch
                    np.testing.assert_array_equal(pred, ref[j : j + 8], err_msg=str(baseline))
                    new.append(values)
                    stats.extend(counts)
        with path.open("xb") as f:
            np.savez(
                f,
                ids=[r["id"] for r in rows],
                role=role,
                parent=rec["parent"],
                new=np.concatenate(new),
                names=names,
                stats=np.array(stats),
                tf32=fast,
            )
        print("Verified", m, len(rows), sha(path), flush=True)


if __name__ == "__main__":
    source, work, args = setup(argparse.ArgumentParser(description=__doc__))
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.inference_mode():
        extract(source, work)
