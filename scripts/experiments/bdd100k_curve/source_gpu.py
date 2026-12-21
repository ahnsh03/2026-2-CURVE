"""Author Medium on the 5000 source RGBs. No candidate or calibration mask is mounted."""

import time
from pathlib import Path
import numpy as np
import torch
import review_extract as source
from bddio import check, save, seal, sha, verify
from medium_plan import HASHES
from source_protocol import SRC


@torch.inference_mode()
def main():
    root = SRC / "features"
    marker = root / "source.done"
    version = sha(Path(__file__))
    if marker.exists():
        check(verify(marker)["code"] == version, "source code changed")
        return
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    net = source.network("public")
    enc = source.encoder(True)
    ds = source.Dataset("gp")
    loader = torch.utils.data.DataLoader(
        ds,
        batch_size=16,
        shuffle=False,
        num_workers=2,
        prefetch_factor=2,
        pin_memory=True,
    )
    offset = 0
    pieces = []
    masks = []
    paths = []
    start = time.time()
    for b in loader:
        x = b.permute(0, 3, 1, 2).contiguous().cuda(non_blocking=True).float() / 255
        drive, lane = net(x)
        base = source.binary_features(enc, x, drive, lane)[:, source.SUBSET]
        extra, mask = source.extra(net, x, drive, lane)
        pieces.append(np.column_stack((base, extra)))
        masks.append(mask)
        if len(masks) == 32 or offset + len(masks) * 16 >= len(ds):
            p = np.concatenate(masks)
            x = np.concatenate(pieces)
            check(np.isfinite(x).all() and len(p) == len(x), "output shape")
            stop = offset + len(p)
            path = root / f"gp_{offset:05}.npz"
            save(path, ids=ds.ids[offset:stop], x_public=x, p_public=p)
            paths.append(path)
            print(stop, round(time.time() - start, 1), flush=True)
            offset = stop
            masks = []
            pieces = []
    check(offset == 5000, "source size")
    seal(
        marker,
        paths,
        code=version,
        extract=sha(Path(source.__file__)),
        weight=HASHES["public"],
        unix=time.time(),
    )
    ds.fp.close()


if __name__ == "__main__":
    main()
