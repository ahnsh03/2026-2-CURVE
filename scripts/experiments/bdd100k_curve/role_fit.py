"""Use only GP training labels, never any held-out labels or attributes."""

import time
from pathlib import Path

import numpy as np
from bddio import (
    C,
    D,
    F,
    G,
    R,
    check,
    read,
    readrows,
    rows,
    save,
    seal,
    sha,
    verify,
    write,
)
from geometry_context import BASE
from role_gp import WIDTH, estimate
from role_plan import NEW, PLAN, SEEDS, H
from sklearn.isotonic import IsotonicRegression

M = H / "models"
OLD = ["global11", "grid55", "pca23"]
MODELS = ["confGP", "role35", "relation44", "shared44", "group44", "ard11", "ard44"]
NAMES = BASE + [
    "r1.luma",
    "r1.saturation",
    "r1.highlight",
    "r2.contrast",
    "r2.edge",
    "r2.log_mass",
]
for r in (3, 4):
    NAMES += [
        f"r{r}.{s}.{a}"
        for s in ("left", "right")
        for a in ("log_mass", "soft", "contrast", "uncovered_road")
    ]
    NAMES += [f"r{r}.outside_road"]
NAMES += [
    "mass4-3",
    "soft4-3",
    "uncovered4-3",
    "mass_lr3",
    "soft_lr3",
    "mass_lr4",
    "soft_lr4",
    "covered_rows",
    "tiny_mass",
]
GROUPS = np.repeat(PLAN["groups"], [11, 6, 9, 9, 9])
check(len(NAMES) == 44, "columns")


def features(split, masks=False):
    meta = verify(H / "features" / (split + ".done"))
    check(meta["checkpoint"] == PLAN["checkpoint"], "model changed")
    check(
        meta["code"] == sha(Path(__file__).with_name("role_features.py")),
        "feature code drift",
    )
    parts = []
    lookup = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(
        1, dtype=np.uint8
    )
    prior = split != NEW
    if prior:
        old = read(C / f"grid_{split}.done")["sha256"]
        original = read(C / f"{split}.done")["sha256"]
    for name in meta["sha256"]:
        with np.load(R / name) as data:
            a = dict(data)
        if prior:
            file = name.split("_")[-1]
            previous = F / f"grid_{split}" / file
            master = F / split / file
            for path, lookup_sha, cols in [
                (previous, old, ["ids", "global11", "local", "entropy"]),
                (master, original, ["ids", "masks"]),
            ]:
                check(
                    sha(path) == lookup_sha[str(path.relative_to(R))],
                    "previous file changed",
                )
                with np.load(path) as old_data:
                    for col in cols:
                        np.testing.assert_array_equal(a[col], old_data[col])
        a["area"] = lookup[a["masks"]].sum(1, dtype=np.int64)
        if not masks:
            del a["masks"]
        parts.append(a)
    result = {k: np.concatenate([a[k] for a in parts]) for k in parts[0]}
    expected = readrows((H if split == NEW else D) / f"{split}.csv")
    np.testing.assert_array_equal(result["ids"], [r["id"] for r in expected])
    np.testing.assert_allclose(
        np.log1p(result["area"] / 80), result["global11"][:, 3], atol=1e-6
    )
    return result


def inputs(data, method):
    x = np.column_stack([data["global11"], data["extra"]])
    if method == "confGP":
        return x[:, 4:5], None, [NAMES[4]]
    if method == "role35":
        return x[:, :35], None, NAMES[:35]
    if method == "ard11":
        return x[:, :11], np.arange(11), NAMES[:11]
    tags = dict(
        shared44=np.zeros(44, int), group44=GROUPS, ard44=np.arange(44), relation44=None
    )
    return x, tags[method], NAMES


def fit():
    M.mkdir(exist_ok=True)
    if (H / "fits.done").exists():
        verify(H / "fits.done")
        return
    verify(H / "plan.done")
    training = features("gp")
    with np.load(G / "gp_labels.npz") as a:
        np.testing.assert_array_equal(training["ids"], a["ids"])
        np.testing.assert_array_equal(training["area"], a["pred"])
        y = a["iou"]
    artifacts = [H / "plan.done", H / "features/gp.done"]
    models = []
    lengths = []
    for seed in SEEDS:
        ix = np.random.default_rng(seed).permutation(len(y))[:1400]
        ix = ix[np.isfinite(y[ix])]
        ids = training["ids"][ix]
        np.testing.assert_array_equal(
            ids, read(G / f"gp1400_s{seed}.json")["training_ids"]
        )
        target = y[ix]
        iso = IsotonicRegression(out_of_bounds="clip").fit(
            training["global11"][ix, 4], target
        )
        p = M / f"calibration_{seed}.npz"
        save(
            p,
            ids=ids,
            x=iso.X_thresholds_,
            y=iso.y_thresholds_,
            median=np.median(target),
        )
        artifacts.append(p)
        for method in MODELS:
            started = time.monotonic()
            x, g, cols = inputs(training, method)
            path = M / f"{method}_{seed}.npz"
            fit, info = estimate(x[ix], target, g)
            save(path, **fit, columns=cols, ids=ids, checkpoint=PLAN["checkpoint"])
            artifacts.append(path)
            models.append(
                dict(
                    model=method,
                    seed=seed,
                    n=len(ix),
                    columns=len(cols),
                    sha256=sha(path),
                    **info,
                )
            )
            for j, length in zip(fit["keep"], fit["length"], strict=True):
                i = NAMES.index(cols[j])
                lengths.append(
                    dict(
                        seed=seed,
                        method=method,
                        feature=cols[j],
                        group=GROUPS[i],
                        length=length,
                        ratio=length / (WIDTH * np.sqrt(len(fit["keep"]))),
                    )
                )
            print(
                seed,
                method,
                len(ix),
                info["success"],
                info["iterations"],
                info["bound_hits"],
                round(time.monotonic() - started, 1),
                flush=True,
            )
    rows(H / "lengths.csv", lengths)
    write(H / "fits.json", models)
    seal(
        H / "fits.done",
        artifacts + [H / "lengths.csv", H / "fits.json"],
        unix=time.time(),
    )


if __name__ == "__main__":
    fit()
