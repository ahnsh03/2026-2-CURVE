"""Validate real masks and the loss graph without performing an optimizer update."""

import argparse
import io
import json
from pathlib import Path
import torch

from inputs import read_input, spec, training_targets
from archive_input import check, read, sha
from twinlite_morai import (
    MaskedTwinLiteLoss,
    configure_twinlite_task,
    load_external_twinlite,
    task_from_checkpoint,
)


def check_head(rows, root, rgb_root, classes, device):
    task = spec(classes)
    xs, masks = zip(
        *(
            read_input(root, rgb_root, r, i, classes, audit_only=True)
            for i, r in enumerate(rows)
        )
    )
    x = torch.stack(xs).to(device).permute(0, 3, 1, 2).float().mul_(1 / 255)
    planes = torch.stack(masks).to(device)
    target, valid = training_targets(planes)
    labels = target["road_marking"]
    included = valid["road_marking"]
    check(torch.equal(planes.cpu(), torch.stack(masks)), "GPU input changed")
    counts = torch.bincount(labels[included], minlength=classes)
    check((counts > 0).all() and len(counts) == classes, "sample missing class")
    net, commit = load_external_twinlite("medium")
    configure_twinlite_task(net, task)
    buf = io.BytesIO()
    torch.save(dict(task_spec=task.as_dict(), model_state_dict=net.state_dict()), buf)
    buf.seek(0)
    state = torch.load(buf, map_location="cpu", weights_only=True)
    restored = task_from_checkpoint(state)
    check(restored == task, "checkpoint class identity")
    other, _ = load_external_twinlite("medium")
    configure_twinlite_task(other, restored)
    other.load_state_dict(state["model_state_dict"], strict=True)
    other.eval().to(device)
    with torch.no_grad():
        drive, marking = other(x)
    check(
        list(marking.shape[1:]) == [classes, 384, 640] and drive.shape[1] == 2,
        "logit shape",
    )
    criterion = MaskedTwinLiteLoss(task_spec=task).to(device)
    # Only the logits require gradients. The network is frozen throughout this test.
    marking = marking.detach().requires_grad_(True)
    loss = criterion((drive, marking), target, valid)
    (grad,) = torch.autograd.grad(loss["loss"], marking)
    mag = grad.abs().sum(dim=1)
    check(
        torch.isfinite(mag).all() and torch.all(mag[~included] == 0), "ignore leakage"
    )
    for k in range(classes):
        check(torch.any(mag[included & (labels == k)] > 0), ("no gradient", k))
    extra_bg = included & ~planes[:, 2].bool()
    check(
        torch.all(labels[extra_bg] == 0) and torch.any(mag[extra_bg] > 0),
        "background gradient",
    )
    altered = marking.detach().clone()
    altered[:, 1].masked_fill_(~included, 50)
    perturb = criterion((drive, altered), target, valid)
    for key in ("road_marking_focal", "road_marking_tversky", "loss"):
        torch.testing.assert_close(loss[key], perturb[key], rtol=0, atol=0)
    altered[:, 1].masked_fill_(extra_bg, 50)
    fp = criterion((drive, altered), target, valid)
    check(fp["loss"] > loss["loss"], "extra false positive not penalized")
    return dict(
        task=task.name,
        upstream=commit,
        shape=list(marking.shape),
        pixels=counts.tolist(),
        ignored=int((~included).sum()),
        ignored_max_abs_gradient=float(mag[~included].max()),
        extra_background=int(extra_bg.sum()),
        extra_background_gradient_pixels=int((extra_bg & (mag > 0)).sum()),
        ignored_logit_loss_difference=float((perturb["loss"] - loss["loss"]).detach()),
        false_lane_loss_increase=float((fp["loss"] - loss["loss"]).detach()),
        checkpoint_roundtrip=True,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("rgb_root", type=Path)
    p.add_argument("locked", type=Path)
    args = p.parse_args()
    protocol = read(args.root / "protocol.json")
    check(sha(args.locked) == protocol["inputs"]["B0"], "B0 ordering")
    with args.locked.open() as f:
        rows = [dict(json.loads(next(f)), index=i, role="B0") for i in range(6)]
    check(set(r["view"] for r in rows) == {"front", "left", "right"}, "camera coverage")
    torch.manual_seed(20261205)
    torch.set_num_threads(2)
    result = dict(
        device=torch.cuda.get_device_name(),
        optimizer_steps=0,
        samples=[r["id"] for r in rows],
        protocol=sha(args.root / "protocol.json"),
        tests=[check_head(rows, args.root, args.rgb_root, c, "cuda") for c in (4, 5)],
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
