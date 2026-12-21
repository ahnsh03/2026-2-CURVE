"""Apply the unmodified simulator perception checkpoint to GP-training photos."""

from io import BytesIO

import torch
from bddio import ROOT, C, D, check, read, sha, verify
from predict import Original, predict

from common.bridge import load_target_model

if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    cp = ROOT / "models/perception/m-v6-cumulative-gp3-20261208/checkpoint.pt"
    key = read(C / "experiment.json")["morai"]
    check(sha(cp) == key, "wrong perception checkpoint")
    net = load_target_model(cp, "cuda", weights="model").model
    for role in ("qa", "gp"):
        if (C / f"transfer_{role}.done").exists():
            verify(C / f"transfer_{role}.done")
            continue
        # Keep random seek/read requests off the shared Windows filesystem.
        ds = Original(role)
        with open(D / (role + ".jpgs"), "rb") as fp:
            ds.fp = BytesIO(fp.read())
        predict(net, ds, "transfer_" + role, key, True)
