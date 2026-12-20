"""One balanced, time-controlled 5-class scratch run. No changes to B1-pair."""

import fcntl
import hashlib
import json
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from masks import grid_from_bytes
from paired_inputs import DATA_ID
from torch.nn import functional as F
from train_pair import (
    OUT,
    PARAMS,
    SEED,
    STEPS,
    UPSTREAM,
    DataLoader,
    MaskedTwinLiteLoss,
    PairedInputs,
    check,
    configure_twinlite_task,
    learning_rate,
    load_external_twinlite,
    read,
    runtime,
    sha,
    spec,
    training_targets,
    write_checkpoint,
    write_json,
)

NAME = "B1-C5"
MANIFEST = Path("/work/train.jsonl")
CLASS_WEIGHTS = [0.5, 1.0, 1.0, 2.0, 1.5]
CE_WEIGHTS = [0.15, 1.0, 1.0, 4.0, 2.0]
CELLS = [(w, h) for w in ("Sunny", "Foggy") for h in (11, 13, 15)]


class Inputs:
    def __init__(self):
        self.rows = list(map(json.loads, MANIFEST.open()))
        self.prior = PairedInputs("B0")
        self.prior.verify()
        self.x = []
        self.g = []
        self.refs = []
        src = OUT / "extension"
        manifest = sha(MANIFEST)
        ext = [r for r in self.rows if r["source"] == "extension"]
        check(
            len(ext) == 12993
            and len(self.rows) == 19998
            and read(src / "complete.json")["train"] == manifest,
            "manifest",
        )
        for off in range(0, len(ext), 128):
            stem = src / f"{off:05}"
            info = read(stem.with_suffix(".json"))
            rgb = stem.with_suffix(".x.npy")
            gt = stem.with_suffix(".zip")
            rows = ext[off : off + 128]
            check(
                info["train"] == manifest
                and sha(rgb) == info["rgb"]
                and sha(gt) == info["gt"]
                and [r["id"] for r in rows] == info["ids"],
                "extension integrity",
            )
            self.x.append(np.load(rgb, mmap_mode="r"))
            with zipfile.ZipFile(gt) as z:
                self.g.extend(z.read(f"{j:03}.grid.z") for j in range(len(rows)))
        for r in self.rows:
            old = r["source"] == "B0"
            i = r["position"]
            check(r["id"] == (self.prior.rows if old else ext)[i]["id"], "view ID")
            self.refs.append((old, i))

    def __getitem__(self, i):
        old, j = self.refs[i]
        if old:
            return self.prior[j]
        return self.x[j // 128][j % 128].copy(), grid_from_bytes(self.g[j])

    def counts(self, ref):
        old, j = ref
        g = grid_from_bytes((self.prior.grids if old else self.g)[j])
        return cv2.calcHist([g[0]], [0], g[1], [5], [0, 5]).ravel().astype(np.int64)


def schedule(cells, counts, steps=STEPS):
    # Cycle without replacement in each stream. Never repeat an image within one batch.
    rng = np.random.default_rng(SEED)

    def draw(ids):
        check(len(ids) > 2, "insufficient positive frames")
        while True:
            yield from rng.permutation(ids)

    indices = [np.flatnonzero(cells == j) for j in range(6)]
    base = [draw(x) for x in indices]
    extra = [[draw(x[counts[x, k] >= 100]) for x in indices] for k in [3, 4]]
    order = []
    for s in range(steps):
        row = [next(it) for it in base]
        for k, it in enumerate(extra):
            stream = it[(s + 3 * k) % 6]
            item = next(stream)
            while item in row:
                item = next(stream)
            row.append(item)
        order.append(row)
    return np.asarray(order)


def objective(pred, targets, valid, criterion, weights):
    key = "road_marking"
    loss = criterion(pred, targets, valid)["loss"]
    cls = targets[key].masked_fill(~valid[key], 255)
    return loss + 0.3 * F.cross_entropy(pred[1], cls, weight=weights, ignore_index=255)


def prepare(ds):
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(4) as pool:
        counts = np.stack(list(pool.map(ds.counts, ds.refs)))
    np.save(OUT / "class_pixels.npy", counts)
    cells = np.array([CELLS.index((r["weather"], r["hour"])) for r in ds.rows])
    order = schedule(cells, counts)
    check(
        np.unique(order).size == len(ds.rows)
        and np.all((counts[order, 3:] >= 100).any(axis=1)),
        "batch coverage",
    )
    by_env = {}
    for j, cell in enumerate(CELLS):
        a = counts[cells == j]
        by_env["%s-%02d" % cell] = dict(
            frames=len(a),
            pixels=a.sum(0).tolist(),
            support100=(a >= 100).sum(0).tolist(),
            seen=int((cells[order] == j).sum()),
        )
    print(by_env)
    protocol = dict(
        **PARAMS,
        experiment=NAME,
        upstream=UPSTREAM,
        task=spec(5).as_dict(),
        parent=None,
        train=sha(MANIFEST),
        version=DATA_ID,
        extension=sha(OUT / "extension/complete.json"),
        cells=by_env,
        order_sha256=hashlib.sha256(order.tobytes()).hexdigest(),
        sample="6 uniform cells + rotating stop and symbol >=100 valid pixels",
        class_weights=CLASS_WEIGHTS,
        aux_ce_weights=CE_WEIGHTS,
        aux_scale=0.3,
        tversky_alpha=0.6,
        selection="final step only; validation, road diagnostic and fixed test are read-only",
        hardware=torch.cuda.get_device_name(),
        code={
            p: sha(Path(p))
            for p in (
                "train_control.py",
                "train_pair.py",
                "paired_inputs.py",
                "masks.py",
                "inputs.py",
            )
        },
    )
    path = OUT / "protocol.json"
    if not path.exists():
        write_json(path, protocol)
    check(read(path) == json.loads(json.dumps(protocol)), "protocol changed")
    np.save(OUT / "order.npy", order)
    return order, sha(path)


def fit(ds, order, protocol):
    runtime()
    folder = OUT / NAME
    folder.mkdir(exist_ok=True)
    final = folder / "checkpoint.pt"
    resume = folder / "resume.pt"
    task = spec(5)
    model, rev = load_external_twinlite("medium")
    check(rev == UPSTREAM, "upstream")
    configure_twinlite_task(model, task)
    model = model.to("cuda", memory_format=torch.channels_last).train()
    criterion = MaskedTwinLiteLoss(
        task_spec=task,
        road_marking_class_weights=CLASS_WEIGHTS,
        road_marking_tversky_alpha=0.6,
    ).cuda()
    weights = torch.tensor(CE_WEIGHTS, device="cuda")
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=PARAMS["base_lr"],
        weight_decay=PARAMS["weight_decay"],
        fused=True,
    )
    start, prior = 0, 0
    if resume.exists() and not final.exists():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        check(state["protocol"] == protocol and state["name"] == NAME, "resume")
        model.load_state_dict(state["model_state_dict"])
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        start, prior = state["step"], state["seconds"]
    if not final.exists():
        loader = DataLoader(
            ds,
            batch_sampler=order[start:].tolist(),
            num_workers=2,
            pin_memory=True,
            multiprocessing_context="fork",
            prefetch_factor=2,
            generator=torch.Generator().manual_seed(SEED),
        )
        tick = time.monotonic()
        for step, (x, m) in enumerate(loader, start + 1):
            opt.param_groups[0]["lr"] = learning_rate(step)
            x = x.cuda(non_blocking=True).permute(0, 3, 1, 2).float().mul_(1 / 255)
            targets, valid = training_targets(m.cuda(non_blocking=True))
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(x)
            loss = objective(
                tuple(v.float() for v in pred), targets, valid, criterion, weights
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 5.0, error_if_nonfinite=True
            )
            opt.step()
            if step == start + 1 or step % 100 == 0:
                elapsed = time.monotonic() - tick
                data = dict(
                    step=step,
                    loss=float(loss.detach()),
                    seconds=prior + elapsed,
                    steps_per_second=(step - start) / elapsed,
                    unix=time.time(),
                )
                with (folder / "steps.jsonl").open("a") as f:
                    print(json.dumps(data, allow_nan=False), file=f)
                print(
                    time.strftime("%T"),
                    step,
                    round(data["loss"], 5),
                    round(data["steps_per_second"], 2),
                )
            if step % 500 == 0:
                state = dict(
                    model_state_dict=model.state_dict(),
                    upstream_commit=rev,
                    task_spec=task.as_dict(),
                    protocol=protocol,
                    parent=None,
                    name=NAME,
                    step=step,
                    seconds=prior + time.monotonic() - tick,
                )
                if step == STEPS:
                    write_checkpoint(final, state)
                else:
                    write_checkpoint(
                        resume,
                        dict(
                            state,
                            optimizer=opt.state_dict(),
                            rng=torch.get_rng_state(),
                            cuda_rng=torch.cuda.get_rng_state(),
                        ),
                    )
    state = torch.load(final, map_location="cpu", weights_only=True)
    check(
        state["step"] == STEPS
        and state["protocol"] == protocol
        and state["name"] == NAME,
        "final",
    )
    model.load_state_dict(state["model_state_dict"], strict=True)
    receipt = dict(
        name=NAME,
        step=STEPS,
        protocol=protocol,
        sha256=sha(final),
        seconds=state["seconds"],
        seen=order.size,
        classes=5,
    )
    write_json(folder / "complete.json", receipt)
    print(receipt)


if __name__ == "__main__":
    with (OUT / "training.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ds = Inputs()
        fit(ds, *prepare(ds))
