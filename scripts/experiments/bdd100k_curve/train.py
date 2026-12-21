"""Fit one scratch Medium. Resumption preserves schedule, Adam state and RNG."""

import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from bddio import (
    SEED,
    STEPS,
    C,
    D,
    M,
    N,
    Pictures,
    check,
    digest,
    read,
    save,
    seal,
    sha,
    temp,
    verify,
)
from torch.utils.data import DataLoader

from twinlite_morai import BINARY_LANE_TASK, MaskedTwinLiteLoss, load_external_twinlite


class Batches(Pictures):
    def __init__(self, split):
        super().__init__(split)
        with np.load(D / (split + "_labels.npz")) as z:
            self.gt = np.stack([z[k] for k in ("drive", "lane")], axis=1)
        check(len(self.gt) == len(self), "wrong labels")

    def __getitem__(self, i):
        return super().__getitem__(i), self.gt[i]


def tensor(x):
    return x.cuda(non_blocking=True).permute(0, 3, 1, 2).float().mul_(1 / 255)


def unpack(y):
    return (
        (
            y.cuda(non_blocking=True).unsqueeze(-1)
            >> torch.arange(7, -1, -1, dtype=torch.uint8, device="cuda")
        )
        & 1
    ).reshape(-1, 2, 360, 640)


def review(model, ds):
    model.eval()
    counts = np.zeros((2, 4), np.int64)
    with torch.inference_mode():
        for x, g in DataLoader(ds, batch_size=8, num_workers=0):
            d, lane_logits = model(tensor(x))
            pred = torch.stack(
                [a[:, :, 12:372].argmax(1) for a in (d, lane_logits)], 1
            ).bool()
            y = unpack(g).bool()
            counts += (
                torch.stack(
                    [v.sum((0, 2, 3)) for v in (pred & y, pred | y, pred, y)], 1
                )
                .cpu()
                .numpy()
            )
    model.train()
    return {
        "dev_probe": counts.tolist(),
        "probe_iou": (counts[:, 0] / np.maximum(counts[:, 1], 1)).tolist(),
    }


def put(p, state):
    torch.save(state, temp(p))
    temp(p).replace(p)


def learn():
    if (C / "trained.done").exists():
        verify(C / "trained.done")
        return
    verify(C / "prepare.done")
    check(
        read(C / "QA_pass.json")["qa"] == sha(C / "qa_ready.json"), "visual QA missing"
    )
    p = read(C / "experiment.json")
    key = digest(
        (
            sha(C / "experiment.json") + sha(C / "prepare.done") + sha(Path(__file__))
        ).encode()
    )
    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(2)
    net, rev = load_external_twinlite("medium")
    check(
        rev == p["upstream"] and p["steps"] == STEPS and p["train"] == N,
        "protocol mismatch",
    )
    net = net.to("cuda", memory_format=torch.channels_last).train()
    opt = torch.optim.AdamW(
        net.parameters(), lr=p["lr"], weight_decay=p["weight_decay"], fused=True
    )
    criterion = MaskedTwinLiteLoss(task_spec=BINARY_LANE_TASK).cuda()
    dataset = Batches("train")
    n = len(dataset)
    check(n == N, "training set")
    probe = torch.utils.data.Subset(Batches("dev"), range(128))
    rng = np.random.default_rng(SEED)
    order = np.concatenate(
        [rng.permutation(n) for _ in range(math.ceil(STEPS * 8 / n))]
    )[: STEPS * 8].reshape(-1, 8)
    save(M / "order.npz", ids=dataset.ids, ix=order)
    prev = M / "resume.pt"
    start = 0
    seconds = 0.0
    if prev.exists():
        obj = torch.load(prev, weights_only=True, map_location="cpu")
        check(obj["key"] == key, "resume mismatch")
        net.load_state_dict(obj["model_state_dict"])
        opt.load_state_dict(obj["opt"])
        start = obj["step"]
        seconds = obj["seconds"]
        torch.set_rng_state(obj["rng"])
        torch.cuda.set_rng_state(obj["cuda"])
        del obj
    print(
        "begin",
        start,
        "GPU",
        torch.cuda.get_device_name(),
        "torch",
        torch.__version__,
        flush=True,
    )
    loader = DataLoader(
        dataset,
        batch_sampler=order[start:].tolist(),
        num_workers=3,
        pin_memory=True,
        multiprocessing_context="fork",
        prefetch_factor=2,
        generator=torch.Generator().manual_seed(SEED),
    )
    start_time = time.perf_counter()
    valid = torch.ones((8, 360, 640), dtype=torch.bool, device="cuda")
    for i, (batch, gt) in enumerate(loader, start + 1):
        rate = p["lr"] * (
            i / 200
            if i <= 200
            else 0.5 * (1 + math.cos(math.pi * (i - 200) / (STEPS - 200)))
        )
        opt.param_groups[0]["lr"] = rate
        x = tensor(batch)
        y = unpack(gt)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = net(x)
        logits = tuple(v.float()[:, :, 12:372] for v in pred)
        loss = criterion(logits, {"drivable": y[:, 0], "lane": y[:, 1]}, valid)["loss"]
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            net.parameters(), 5.0, error_if_nonfinite=True
        )
        opt.step()
        if i % 100 == 0 or i == start + 1:
            current = float(loss.detach())
            dt = time.perf_counter() - start_time
            snap = dict(
                step=i,
                loss=current,
                grad=float(norm),
                lr=rate,
                seconds=seconds + dt,
                steps_per_second=(i - start) / dt,
                unix=time.time(),
                peak_bytes=torch.cuda.max_memory_allocated(),
            )
            if i % 1000 == 0 or i == 100:
                snap.update(review(net, probe))
            print(snap, flush=True)
            with open(M / "steps.jsonl", "a") as f:
                print(json.dumps(snap, allow_nan=False), file=f)
        if i % 1000 == 0:
            state = dict(
                model_state_dict=net.state_dict(),
                step=i,
                seconds=seconds + time.perf_counter() - start_time,
                upstream_commit=rev,
                key=key,
                task_spec=BINARY_LANE_TASK.as_dict(),
            )
            if i in p["checkpoints"]:
                put(M / f"BDD-B0-s{i}.pt", state)
            put(
                prev,
                dict(
                    **state,
                    opt=opt.state_dict(),
                    rng=torch.get_rng_state(),
                    cuda=torch.cuda.get_rng_state(),
                ),
            )
    final = M / "BDD-B0-s15000.pt"
    state = torch.load(final, map_location="cpu", weights_only=True)
    check(state["key"] == key and state["step"] == STEPS, "final")
    seal(
        C / "trained.done",
        [M / f"BDD-B0-s{i}.pt" for i in p["checkpoints"]] + [M / "order.npz"],
        model_sha=sha(final),
        seconds=state["seconds"],
        steps=STEPS,
        key=key,
        device=torch.cuda.get_device_name(),
        torch_version=str(torch.__version__),
        seen=STEPS * 8,
    )
    print("TRAINED", read(C / "trained.done"), flush=True)


if __name__ == "__main__":
    learn()
