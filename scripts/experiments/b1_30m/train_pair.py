"""Run the fixed B0 scratch schedule on B1 side-radius masks, one head at a time."""

import fcntl
import hashlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from twinlite_morai import (
    MaskedTwinLiteLoss,
    configure_twinlite_task,
    load_external_twinlite,
    task_from_checkpoint,
)

from archive_input import check, read, sha
from build import write_json
from inputs import spec, training_targets
from paired_inputs import BASE_ID, DATA_ID, LIST, LOCKED, PairedInputs

OUT = Path("/runout")
STEPS, BATCH, SEED = 10000, 8, 20261205
N = 26001
UPSTREAM = "90f1b8695ae311d5123b05f8534b2e11e42499d2"
PARAMS = dict(
    steps=STEPS,
    batch=BATCH,
    seed=SEED,
    base_lr=0.0005,
    weight_decay=0.0001,
    warmup_steps=200,
)


def schedule():
    rng = np.random.default_rng(SEED)
    indices = np.concatenate(
        [rng.permutation(N) for _ in range(math.ceil(STEPS * BATCH / N))]
    )
    return indices[: STEPS * BATCH].reshape(STEPS, BATCH)


def learning_rate(step):
    warm = PARAMS["warmup_steps"]
    return PARAMS["base_lr"] * (
        step / warm
        if step <= warm
        else 0.5 * (1 + math.cos(math.pi * (step - warm) / (STEPS - warm)))
    )


def runtime():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


def lock_protocol(order):
    source = LOCKED / "protocol.json"
    check(
        sha(source)
        == "6926db4663e0c5160b27faaac48581d98507bff73e156f78700c7612999e11f8",
        "B0 protocol",
    )
    check(all(read(source)[k] == v for k, v in PARAMS.items()), "schedule drift")
    check(sha(Path("/b0/checkpoint.pt")) == BASE_ID, "B0 weights")
    code = Path(__file__).resolve().parent
    files = [
        code / name
        for name in ("train_pair.py", "paired_inputs.py", "inputs.py", "masks.py")
    ]
    files.extend(
        (code.parents[2] / "src/twinlite_morai" / name)
        for name in ("tasks.py", "losses.py")
    )
    protocol = dict(
        **PARAMS,
        experiment="B1-side-radius-v2-scratch",
        data=DATA_ID,
        b0=BASE_ID,
        parent=None,
        train_role="B0",
        frames=N,
        seen=order.size,
        views_manifest=sha(LIST),
        order_sha256=hashlib.sha256(order.tobytes()).hexdigest(),
        optimizer="fused AdamW",
        clip_norm=5,
        batchnorm="train",
        loss="MaskedTwinLiteLoss defaults",
        schedule="linear warmup + cosine",
        upstream=UPSTREAM,
        scale="medium",
        heads=[4, 5],
        precision="BF16 forward, FP32 loss",
        control="Map valid class 4 to background. Share both validity masks.",
        evaluation="Final only. Each of 432 cells pools 5 frames. Average cells per weather/daypart, then average 18 environments and worst 4. Check stopline positives on B0_validation.",
        hardware=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        files={p.name: sha(p) for p in files},
    )
    path = OUT / "protocol.json"
    if not path.exists():
        write_json(path, protocol)
    check(read(path) == protocol, "incompatible run folder")
    orders = OUT / "order.npy"
    if not orders.exists():
        np.save(orders, order)
    check(np.array_equal(order, np.load(orders)), "order changed")
    return sha(path)


def write_checkpoint(path, state):
    tmp = path.with_suffix(".partial")
    torch.save(state, tmp)
    tmp.replace(path)


def fit(classes, ds, order, protocol):
    name = f"B1-{classes}C"
    folder = OUT / name
    folder.mkdir(exist_ok=True)
    final = folder / "checkpoint.pt"
    resume = folder / "resume.pt"
    receipt = folder / "complete.json"
    if receipt.exists():
        record = read(receipt)
        check(
            record["protocol"] == protocol
            and record["sha256"] == sha(final)
            and record["step"] == STEPS,
            name,
        )
        print(name, "verified existing result")
        return
    runtime()
    task = spec(classes)
    ds.classes = classes
    model, rev = load_external_twinlite("medium")
    check(rev == UPSTREAM, "upstream")
    configure_twinlite_task(model, task)
    initial = hashlib.sha256()
    for key, tensor in model.state_dict().items():
        if not key.startswith("out_ll."):
            initial.update(tensor.cpu().numpy().tobytes())
    prefix = initial.hexdigest()
    if classes == 5:
        check(
            prefix == read(OUT / "B1-4C/complete.json")["shared_initial_state"],
            "initial weights",
        )
    model = model.to("cuda", memory_format=torch.channels_last).train()
    criterion = MaskedTwinLiteLoss(task_spec=task).cuda()
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=PARAMS["base_lr"],
        weight_decay=PARAMS["weight_decay"],
        fused=True,
    )
    start = 0
    prior_seconds = 0
    if resume.exists() and not final.exists():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        check(
            state["protocol"] == protocol
            and state["name"] == name
            and state["step"] < STEPS,
            "resume",
        )
        model.load_state_dict(state["model_state_dict"])
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        start = state["step"]
        prior_seconds = state["seconds"]
        del state
    log = folder / "steps.jsonl"
    if not final.exists():
        if log.exists():
            lines = log.read_text().splitlines()
            kept = [
                ln
                for ln in lines
                if ln.endswith("}") and json.loads(ln)["step"] <= start
            ]
            log.write_text("".join(ln + "\n" for ln in kept))
        print(name, "starting after", start, "shared init", prefix)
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
            rate = learning_rate(step)
            opt.param_groups[0]["lr"] = rate
            x = x.cuda(non_blocking=True).permute(0, 3, 1, 2).float().mul_(1 / 255)
            targets, valid = training_targets(m.cuda(non_blocking=True))
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(x)
            loss = criterion(tuple(v.float() for v in pred), targets, valid)["loss"]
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
                    lr=rate,
                    seconds=prior_seconds + elapsed,
                    steps_per_second=(step - start) / elapsed,
                    unix=time.time(),
                    peak_bytes=torch.cuda.max_memory_allocated(),
                )
                with log.open("a") as f:
                    print(json.dumps(data, allow_nan=False), file=f)
                print(
                    name,
                    time.strftime("%T"),
                    step,
                    round(data["loss"], 6),
                    round(data["steps_per_second"], 2),
                    "steps/s",
                )
            if step % 500 == 0:
                state = dict(
                    model_state_dict=model.state_dict(),
                    upstream_commit=rev,
                    task_spec=task.as_dict(),
                    protocol=protocol,
                    parent=None,
                    name=name,
                    step=step,
                    seconds=prior_seconds + time.monotonic() - tick,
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
        task_from_checkpoint(state) == task
        and state["protocol"] == protocol
        and state["step"] == STEPS
        and state["name"] == name,
        "final identity",
    )
    model.load_state_dict(state["model_state_dict"], strict=True)
    write_json(
        receipt,
        dict(
            name=name,
            step=STEPS,
            protocol=protocol,
            sha256=sha(final),
            seen=order.size,
            seconds=state["seconds"],
            shared_initial_state=prefix,
            classes=classes,
        ),
    )
    print("Complete", name, read(receipt))


def main():
    with (OUT / "training.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        order = schedule()
        protocol = lock_protocol(order)
        print("Protocol", protocol)
        ds = PairedInputs("B0")
        ds.verify()
        check(len(ds) == N, "size")
        for classes in (4, 5):
            fit(classes, ds, order, protocol)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
