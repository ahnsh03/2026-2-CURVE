"""Isolated from-scratch TwinLiteNet+ training, recovery and sealed evaluation."""

import argparse
import csv
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from prepare import BATCH, SEED, check, digest
from run import NAMES, POLICY_PATH, ROOT, TASK, MaskedTwinLiteLoss, build, cropped, objective
from scratch_eval import evaluate, unpack
from scratch_plan import DEV, EPOCHS, PER_EPOCH, STEPS, TOTAL, TRAIN

PLAN = Path("/plan")
CACHE = Path("/cache")
OUT = Path("/outputs")
FRAME = 640 * 360 * 4
LR = 0.0003
WD = 0.01
FIELDS = ("step", "epoch", "batch", "lr", "loss", "steps_per_second", "gpu_peak_mib")


def atomic(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    if path.suffix == ".pt":
        torch.save(value, temp)
    else:
        temp.write_text(json.dumps(value, indent=2, allow_nan=False))
    temp.replace(path)


class Frames(Dataset):
    def __init__(self, role):
        self.role = role
        self.meta = np.load(PLAN / (role + ".npy"), allow_pickle=False)
        self.files = {}

    def __len__(self):
        return len(self.meta)

    def __getitem__(self, index):
        shard, pos = divmod(int(index), 256)
        if shard not in self.files:
            self.files[shard] = (CACHE / f"{self.role}-{shard:04d}.bin").open("rb")
        raw = os.pread(self.files[shard].fileno(), FRAME, pos * FRAME)
        check(len(raw) == FRAME, (self.role, index))
        cell, px = self.meta[index]
        return torch.frombuffer(bytearray(raw), dtype=torch.uint8), int(cell), int(px), int(index)


def batches(ds, order=None, workers=6):
    # The loader never consumes the model RNG, including after a mid-epoch restart.
    return DataLoader(
        ds,
        sampler=order,
        batch_size=BATCH,
        num_workers=workers,
        pin_memory=True,
        generator=torch.Generator().manual_seed(SEED),
    )


def contract():
    schedule = json.loads((PLAN / "schedule.json").read_text())
    cache = json.loads((PLAN / "cache.json").read_text())
    check(
        cache["pairs"] == schedule["pairs"] and cache["policy"] == digest(POLICY_PATH), "cache mismatch"
    )
    check(cache["shard"] == 256 and cache["format"] == "rgb-hwc-u8+target-u8-drive-bit3-v1", "format")
    identity = json.loads((CACHE / "identity.json").read_text())
    check(identity == {k: v for k, v in cache.items() if k != "hashes"}, "cache identity")
    for name, h in schedule["sha256"].items():
        check(digest(PLAN / name) == h, name)
    for role, n in cache["sizes"].items():
        for start in range(0, n, 256):
            p = CACHE / f"{role}-{start // 256:04d}.bin"
            check(
                p.stat().st_size == min(256, n - start) * FRAME
                and p.with_suffix(".sha256").read_text() == cache["hashes"][p.name],
                str(p),
            )
    orders = np.load(PLAN / "order.npy", allow_pickle=False)
    check(orders.shape == (EPOCHS, PER_EPOCH) and schedule["steps"] == TOTAL, "budget")
    check(np.array_equal(np.unique(orders), np.arange(77959)), "coverage")
    paths = [
        ROOT / "src/twinlite_morai",
        ROOT / "third_party/TwinLiteNetPlus/model",
        Path(__file__).parent,
    ]
    files = {str(p.relative_to(ROOT)): digest(p) for folder in paths for p in folder.glob("*.py")}
    meta = dict(
        init="scratch",
        parent=None,
        classes=list(NAMES),
        size="medium",
        seed=SEED,
        lr=LR,
        weight_decay=WD,
        optimizer="AdamW",
        scheduler="CosineAnnealingLR",
        loss="MaskedTwinLiteLoss",
        batch=BATCH,
        epochs=EPOCHS,
        steps=TOTAL,
        schedule=digest(PLAN / "schedule.json"),
        cache=digest(PLAN / "cache.json"),
        source=files,
        image=os.environ.get("IMAGE_ID"),
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(),
        precision="float32",
        selection="dev_road_18_macro_sign_iou",
    )
    return orders, meta


def init():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    net = build("scratch")[0].cuda().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WD)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, TOTAL)
    return net, opt, scheduler


def save(path, state, meta, step, best, epoch):
    net, opt, scheduler = state
    numpy_rng = np.random.get_state()
    atomic(
        path,
        dict(
            config=meta,
            step=step,
            next_epoch=step // STEPS + 1,
            next_batch=step % STEPS,
            best=best,
            best_epoch=epoch,
            model_state_dict=net.state_dict(),
            optimizer=opt.state_dict(),
            scheduler=scheduler.state_dict(),
            cpu_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state(),
            python_rng=random.getstate(),
            numpy_rng=(numpy_rng[0], numpy_rng[1].tolist(), *numpy_rng[2:]),
        ),
    )


def restore(path, state, meta):
    obj = torch.load(path, map_location="cpu", weights_only=True)
    check(obj["config"] == meta, "version or configuration changed")
    net, opt, scheduler = state
    net.load_state_dict(obj["model_state_dict"])
    opt.load_state_dict(obj["optimizer"])
    scheduler.load_state_dict(obj["scheduler"])
    check(scheduler.last_epoch == obj["step"], "scheduler mismatch")
    torch.set_rng_state(obj["cpu_rng"])
    torch.cuda.set_rng_state(obj["cuda_rng"])
    random.setstate(obj["python_rng"])
    np.random.set_state(obj["numpy_rng"])
    return obj["step"], obj["best"], obj["best_epoch"]


def validate_batch(pred, net, m, px):
    check(pred[1].shape == (8, 5, 360, 640) and pred[0].shape == (8, 2, 360, 640), "heads")
    check(np.array_equal((m == 4).sum((1, 2)).cpu().numpy(), px), "sign mismatch")
    grad = net.out_ll.conv2.conv.weight.grad[4]
    check(torch.isfinite(grad).all() and grad.abs().sum() > 0, "road_sign gradient")


def step_once(state, batch, loss, verify=False):
    net, opt, scheduler = state
    net.train()
    opt.zero_grad(set_to_none=True)
    x, d, m, _, px, _ = unpack(batch)
    pred = cropped(net, x)
    val = objective(loss, pred, d, m)
    check(torch.isfinite(val), "nonfinite loss")
    val.backward()
    if verify:
        validate_batch(pred, net, m, px)
    opt.step()
    scheduler.step()
    return val.item()


def check_gpu(train):
    meta = train.meta
    ix = [int(np.flatnonzero((meta[:, 0] // 24 == w) & (meta[:, 1] >= 100))[0]) for w in range(6)]
    ix += np.flatnonzero(meta[:, 1] == 0)[:2].tolist()
    batch = next(iter(batches(train, ix, 0)))
    net = init()[0].eval()
    x, d, m, _, px, _ = unpack(batch)
    pred = cropped(net, x)
    val = objective(MaskedTwinLiteLoss(task_spec=TASK), pred, d, m)
    val.backward()
    check(torch.isfinite(val), "loss")
    validate_batch(pred, net, m, px)
    print("GPU CHECK", float(val.detach()), "sign pixels", int(px.sum()), "updates", 0, flush=True)


def smoke(orders, meta, train):
    # Stop and reconstruct the optimizer, model, sampler position and RNGs after step 50.
    loss = MaskedTwinLiteLoss(task_spec=TASK)
    state = init()
    elapsed = 0.0
    values = []
    path = Path("/tmp/smoke.pt")
    for offset in (0, 50):
        if offset:
            before = state[0].out_ll.conv2.conv.weight.detach().clone()
            rng = torch.cuda.get_rng_state()
            state = init()
            check(restore(path, state, meta) == (50, -1, 0), "resume position")
            check(
                torch.equal(before, state[0].out_ll.conv2.conv.weight)
                and torch.equal(rng, torch.cuda.get_rng_state()),
                "resume state",
            )
        start = time.monotonic()
        for batch in batches(train, orders[0, offset * BATCH : (offset + 50) * BATCH].tolist()):
            values.append(step_once(state, batch, loss, verify=True))
        torch.cuda.synchronize()
        elapsed += time.monotonic() - start
        if not offset:
            save(path, state, meta, 50, -1, 0)
    check(len(values) == state[2].last_epoch == 100, "smoke steps")
    start = time.monotonic()
    evaluate(state[0], batches(Frames("dev_road"), list(range(256))))
    seconds = time.monotonic() - start
    result = dict(
        steps=100,
        resume_at=50,
        seconds=elapsed,
        loss_first=values[0],
        loss_last=values[-1],
        validation_256_seconds=seconds,
        estimated_hours=(elapsed * TOTAL / 100 + seconds * 4696 * 14 / 256) / 3600,
        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        config=meta,
    )
    atomic(OUT / "smoke.json", result)
    print("SMOKE", {k: v for k, v in result.items() if k != "config"}, flush=True)


def ledger(path, step):
    saved = []
    if path.exists():
        with path.open() as f:
            saved = [r for r in csv.DictReader(f) if int(r["step"]) <= step]
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(saved)
    tmp.replace(path)


def fit(orders, meta, train, resume):
    run = OUT / "main"
    check(json.loads((OUT / "smoke.json").read_text())["config"] == meta, "need matching smoke")
    state = init()
    net, opt, scheduler = state
    loss = MaskedTwinLiteLoss(task_spec=TASK)
    if resume:
        step, best, best_epoch = restore(run / "last.pt", state, meta)
    else:
        run.mkdir(exist_ok=False)
        atomic(run / "config.json", meta)
        step, best, best_epoch = 0, -1, 0
        save(run / "last.pt", state, meta, step, best, best_epoch)
    log = run / "train_metrics.csv"
    ledger(log, step)
    print("START", step, "/", TOTAL, flush=True)
    for e in range(step // STEPS, EPOCHS):
        start = time.monotonic()
        losses = []
        order = orders[e, (step % STEPS) * BATCH :].tolist()
        for batch in batches(train, order):
            losses.append(step_once(state, batch, loss))
            step += 1
            if step % 100 == 0 or step % STEPS == 0:
                speed = len(losses) / (time.monotonic() - start)
                record = (
                    step,
                    e + 1,
                    (step - 1) % STEPS + 1,
                    opt.param_groups[0]["lr"],
                    float(np.mean(losses)),
                    speed,
                    torch.cuda.max_memory_allocated() / 2**20,
                )
                with log.open("a", newline="") as f:
                    csv.writer(f).writerow(record)
                print("STEP", *record, flush=True)
                losses.clear()
                start = time.monotonic()
            if step % 500 == 0 and step % STEPS:
                save(run / "last.pt", state, meta, step, best, best_epoch)
        check(step == (e + 1) * STEPS, "epoch step")
        metrics = {role: evaluate(net, batches(Frames(role))) for role in DEV}
        score = metrics["dev_road"]["macro_sign_iou"]
        check(metrics["dev_road"]["defined_groups"] == 18 and np.isfinite(score), "validation groups")
        atomic(run / f"dev-{e + 1:02d}.json", metrics)
        if score > best:
            best, best_epoch = score, e + 1
            atomic(
                run / "best.pt",
                dict(config=meta, epoch=best_epoch, score=best, model_state_dict=net.state_dict()),
            )
        save(run / "last.pt", state, meta, step, best, best_epoch)
        print("DEV", e + 1, score, "BEST", best_epoch, best, metrics["dev_road"]["pooled"], flush=True)
    atomic(
        run / "complete.json",
        dict(steps=step, best=best, best_epoch=best_epoch, sha256=digest(run / "best.pt")),
    )
    print("TRAIN COMPLETE", step, best_epoch, best, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["check", "smoke", "train", "resume", "test", "report"])
    mode = p.parse_args().mode
    torch.set_num_threads(2)
    check(torch.cuda.is_available(), "CUDA required")
    orders, meta = contract()
    train = Frames(TRAIN)
    if mode == "check":
        check_gpu(train)
    elif mode == "smoke":
        smoke(orders, meta, train)
    elif mode in ("train", "resume"):
        fit(orders, meta, train, mode == "resume")
    else:
        from scratch_report import test, report

        if mode == "test":
            test(OUT / "main", meta, Frames, batches)
        report(OUT / "main")


if __name__ == "__main__":
    main()
