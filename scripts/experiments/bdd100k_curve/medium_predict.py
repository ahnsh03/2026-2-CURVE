"""Only RGBs and two state dicts enter this container. No test labels or metadata."""

import time
from pathlib import Path

import numpy as np
import torch
from bddio import Pictures, check, save, seal, sha, verify
from geometry_design import SUBSET
from geometry_extract import encoder
from medium_plan import HASHES, SPEC, WEIGHTS, U
from predict import binary_features
from role_features import open_ds
from torch.utils.data import DataLoader

from twinlite_morai import load_external_twinlite


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    models = {}
    for name, path in WEIGHTS.items():
        check(sha(path) == HASHES[name], name)
        model, rev = load_external_twinlite("medium")
        check(rev == SPEC["repo"], "unverified repo")
        state = torch.load(path, map_location="cpu", weights_only=True)
        if name == "b0":
            check(
                state["step"] == 15000 and state["upstream_commit"] == rev,
                "bad checkpoint",
            )
            state = state["model_state_dict"]
        model.load_state_dict(state, strict=True)
        check(
            all(torch.isfinite(t).all() for t in model.state_dict().values()),
            "nonfinite",
        )
        print(
            name,
            rev,
            len(state),
            sum(v.numel() for v in model.parameters()),
            flush=True,
        )
        models[name] = model.cuda().eval()
    enc = encoder(True)
    root = U / "features"
    version = sha(Path(__file__))
    for split in ("gp", "val"):
        marker = root / f"{split}.done"
        if marker.exists():
            check(verify(marker)["code"] == version, "predictor changed")
            continue
        ds = Pictures(split)
        with open_ds(ds) as buf:
            ds.fp = buf
            loader = DataLoader(
                ds,
                batch_size=16,
                shuffle=False,
                num_workers=2,
                pin_memory=True,
                prefetch_factor=2,
            )
            paths, waiting, offset = [], [], 0
            start = time.time()
            for b in loader:
                x = (
                    b.permute(0, 3, 1, 2).contiguous().cuda(non_blocking=True).float()
                    / 255.0
                )
                batch = {}
                for name, net in models.items():
                    drive, lane = net(x)
                    check(lane.shape == (len(x), 2, 384, 640), "wrong lane shape")
                    batch["x_" + name] = binary_features(enc, x, drive, lane)[:, SUBSET]
                    pred = lane.argmax(1)[:, 12:-12].cpu().numpy().astype(np.uint8)
                    batch["p_" + name] = np.packbits(pred.reshape(len(x), -1), axis=1)
                waiting.append(batch)
                if len(waiting) == 32 or offset + len(waiting) * 16 >= len(ds):
                    data = {k: np.concatenate([v[k] for v in waiting]) for k in batch}
                    check(
                        all(np.isfinite(v).all() for v in data.values()),
                        "nonfinite output",
                    )
                    end = offset + len(data["p_b0"])
                    dst = root / f"{split}_{offset:05}.npz"
                    save(dst, ids=ds.ids[offset:end], **data)
                    paths.append(dst)
                    print(split, end, round(time.time() - start, 1), flush=True)
                    waiting = []
                    offset = end
            check(offset == len(ds), "wrong count")
        del ds, buf, loader
        seal(
            marker,
            paths,
            code=version,
            weights=HASHES,
            rows=offset,
            torch=torch.__version__,
            device=torch.cuda.get_device_name(),
        )


if __name__ == "__main__":
    main()
