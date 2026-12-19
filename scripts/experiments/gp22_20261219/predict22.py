"""Score a batch with the offline GP22. The live model loader is independent."""

import argparse
from pathlib import Path

import numpy as np
from archive import DOCS, REPO, check, read, sha
from blind import digest_ids
from dataset import csv_out
from environment_fields import CUT, FIELDS, checked_fields, fixed_path, read_fixed
from iou_cv import SpatialQualityGP
from lock_lists import moments
from policy22 import Choice, ranking
from pool22 import COLS, config
from sources import FOUR
from study import TARGETS

PROFILES = ("base", "selected")
POLICIES = (
    "original",
    "iou",
    "spatial",
    "prior",
    "gate",
    "blend",
    "optimized",
    "conservative",
    "equal",
    "transfer",
)


def restored_input(path, root):
    """Resolve only exact frozen inputs, keeping the requested GP root independent."""
    if path.parent.parent != root:
        return path
    dest = fixed_path(root.parent).parent
    receipt = dest / "migration.json"
    if not receipt.exists():
        return path
    name = path.relative_to(root).as_posix()
    record = read(receipt).get(name)
    if record is None or sha(path) != record["source_sha256"]:
        return path
    restored = dest / name
    check(sha(restored) == record["sha256"], restored)
    return restored


def inputs(path, outputs=None):
    with np.load(path, allow_pickle=False) as z:
        check(z["columns"].tolist() == COLS, "expected exact ordered GP22 columns")
        ids, x, digest = z["ids"], z["x"], str(z["parent"])
        if any(k in z for k in FIELDS):
            fields = checked_fields(z, ids)
        else:
            check("group" in z, "missing environment fields")
            g = z["group"]
            check(g.shape == ids.shape and g.dtype.kind in "iu"
                  and np.all((g >= 0) & (g < len(CUT))), "RGB groups 0..3")
            # Only an ID-verified table can disambiguate equal cutoffs.
            if outputs is not None and path.name == "fixed_test.npz" and fixed_path(outputs).exists():
                fields = read_fixed(outputs, ids)
                check(np.array_equal(CUT[g], fields["review_threshold"]), "legacy fixed cutoff")
            else:
                fields = dict(review_group=g, review_threshold=CUT[g])
    check(
        ids.ndim == 1
        and ids.dtype.kind == "U"
        and len(set(ids)) == len(ids) > 0
        and x.shape == (len(ids), 22)
        and x.dtype.kind in "iuf"
        and np.isfinite(x).all(),
        "unique IDs and finite 22-column matrix",
    )
    return ids, x, fields, digest


def infer(folder, root, seal, digest, x):
    for f in ("gp.npz", "calibration.npz"):
        check(sha(folder / f) == seal["files"][str((folder / f).relative_to(root))], f)
    gp = SpatialQualityGP.load(folder / "gp.npz")
    check(digest == str(gp.checkpoint_sha256_), "perception checkpoint")
    check(
        gp.feature_names_.tolist() == COLS == seal["columns"] and gp.target_names_.tolist() == TARGETS,
        "GP profile",
    )
    with np.load(folder / "calibration.npz") as z:
        ref = {k: z[k] for k in ("mean", "cov", "q")}
    return moments(gp, x), ref


def predict(path, root, report, parent, profile, policy, fraction, review_profile=None):
    if review_profile is None:
        review_profile = profile
    check(
        parent in FOUR and profile in PROFILES and review_profile in PROFILES and policy in POLICIES,
        "model or policy",
    )
    ids, x, fields, digest = inputs(restored_input(Path(path).resolve(), root.resolve()), root.parent)
    g = fields["review_group"]
    check(
        0 < fraction <= 1 and int(fraction * len(ids)) >= 1, "budget selects no frames or is invalid"
    )
    seal = read(report / "seal.json")
    check(sha(report / "variants.json") == seal["sources"]["variants.json"], "policy receipt")
    v = read(report / "variants.json")[review_profile + "__" + policy]
    z, ref = infer(root / parent / profile, root, seal, digest, x)
    mu = z["mean"][:, 0].clip(0, 1)
    width = z["sd"] * ref["q"]
    if profile != review_profile:
        z, ref = infer(root / parent / review_profile, root, seal, digest, x)
    choice = Choice(**v["policy"])
    order = ranking(choice, z, ref, g, ids.argsort().argsort())
    uses_cut = choice.mode == "gate" or (choice.mode == "margin" and choice.iou != 0)
    return dict(
        ids=ids,
        **fields,
        policy_threshold=choice.cuts[g] if uses_cut else None,
        order=order,
        mu=mu,
        lower=(mu - width).clip(0, 1),
        upper=(mu + width).clip(0, 1),
        selected=order[: int(fraction * len(order))],
    )


def main():
    cfg = config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", required=True, choices=FOUR)
    parser.add_argument("--root", type=Path, default=REPO.parent / "outputs" / cfg["run"])
    parser.add_argument("--report", type=Path, default=DOCS / "gp22-20261219" / "results")
    parser.add_argument(
        "--profile", choices=PROFILES, default=cfg["profile"], help="GP for IoU estimates"
    )
    parser.add_argument(
        "--review-profile", choices=PROFILES, help="Optional second GP for review ranking only"
    )
    parser.add_argument("--policy", choices=POLICIES, default=cfg["policy"])
    parser.add_argument(
        "--budget", type=float, default=cfg["budget"], help="Fraction of frames, e.g. 0.2"
    )
    parser.add_argument("input", type=Path, help="NPZ with ids, parent, columns, x and environment fields")
    parser.add_argument("output", type=Path, help="Fresh CSV file for the complete ranking")
    a = parser.parse_args()
    review = a.review_profile or a.profile
    z = predict(a.input, a.root, a.report, a.parent, a.profile, a.policy, a.budget, review)
    csv_out(
        a.output,
        [
            dict(
                rank=j + 1,
                id=z["ids"][i],
                selected=int(j < len(z["selected"])),
                environment_cluster=z["environment_cluster"][i] if "environment_cluster" in z else "",
                environment_ood=int(z["environment_ood"][i]) if "environment_ood" in z else "",
                review_group=z["review_group"][i],
                review_threshold=z["review_threshold"][i],
                policy_threshold=z["policy_threshold"][i] if z["policy_threshold"] is not None else "",
                iou=z["mu"][i],
                lower90=z["lower"][i],
                upper90=z["upper"][i],
                iou_profile=a.profile,
                review_profile=review,
                policy=a.policy,
            )
            for j, i in enumerate(z["order"])
        ],
    )
    print(a.profile, review, a.policy, len(z["selected"]), digest_ids(z["ids"][z["selected"]]))


if __name__ == "__main__":
    main()
