"""Only GP_fit images are mounted. Re-run the frozen network, with and without photometric stress."""

from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from archive import check, read, sha
from extract import masks, summaries
from measurements import regions
from single20 import extract

from common.bridge import load_target_model
from quality_estimation.spatial_features import SpatialProfile

OUT = Path("/extra")
RGB = Path("/fit")
GROUP = ("native", "dark", "haze", "blur")
PROFILE = SpatialProfile.load()
ROI = masks(PROFILE)


def stress(x, kind):
    z = x.clone()
    rgb = x[:, :, 12:372]
    if kind == "dark":
        pixels = rgb.pow(1.8) * 0.43
    elif kind == "haze":
        pixels = 0.76 + 0.18 * rgb
    elif kind == "blur":
        pixels = F.avg_pool2d(rgb, (5, 17), stride=1, padding=(2, 8), count_include_pad=False)
    else:
        raise ValueError(kind)
    z[:, :, 12:372] = torch.round(pixels * 255) / 255.0
    return z


def forward(net, x, regions22):
    drive, marking = net(x)
    first = extract(x, marking, regions22)
    cls = marking.float().softmax(1).argmax(1)[:, 12:372]
    lane = (cls == 1) | (cls == 2)
    binary = torch.stack([drive.argmax(1)[:, 12:372] == 1, lane], 1)
    planes = (F.avg_pool2d(binary.float(), 2) * 255).round().byte().cpu().numpy()
    nf = np.asarray([summaries(a, ROI)[2:] for a in planes])
    return np.column_stack((first, nf)), np.packbits(lane.cpu().numpy(), axis=-1)


def run():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    mask = regions(PROFILE, "cuda")
    print(torch.__version__, torch.cuda.get_device_name(), flush=True)
    for m in ("B0", "GP1", "GP2", "GP3"):
        t0 = perf_counter()
        checkpoint = Path("/checkpoints") / m / "checkpoint.pt"
        digest = sha(checkpoint)
        torch.backends.cudnn.deterministic = m != "B0"
        torch.backends.cudnn.allow_tf32 = m == "B0"
        net = load_target_model(checkpoint, "cuda", weights="model").model.eval()
        for j, off in enumerate([0, *range(2432, 5955, 128)]):
            dst = OUT / f"{m}-{off:05}.npz"
            info = read(RGB / f"{off:05}.json")
            if dst.exists():
                with np.load(dst) as z:
                    check(
                        str(z["parent"]) == digest
                        and z["ids"].tolist() == info["ids"]
                        and str(z["source"]) == sha(Path(__file__)),
                        dst,
                    )
                continue
            img = np.load(RGB / f"{off:05}.x.npy")
            check(len(img) == len(info["ids"]), dst)
            store = {"native": []}
            if off:
                store["stress"] = []
            kinds = []
            for idx, batch in enumerate(torch.from_numpy(img).split(8)):
                x = batch.cuda().permute(0, 3, 1, 2).float().mul_(1 / 255)
                store["native"].append(forward(net, x, mask))
                if off:
                    kind = GROUP[1 + ((off // 8 + idx) % 3)]
                    kinds.extend([kind] * len(batch))
                    store["stress"].append(forward(net, stress(x, kind), mask))
            payload = {}
            for mode, values in store.items():
                payload[mode], payload[mode + "_mask"] = (np.concatenate(a) for a in zip(*values))
            with dst.with_suffix(".part").open("wb") as f:
                np.savez_compressed(
                    f,
                    **payload,
                    ids=info["ids"],
                    types=kinds,
                    parent=digest,
                    source=sha(Path(__file__)),
                    device=torch.cuda.get_device_name(),
                )
            dst.with_suffix(".part").replace(dst)
            if j % 5 == 0 or off == 5888:
                print(m, off, round(perf_counter() - t0, 1), flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        run()
