"""Summarize sealed lists. Only aggregate files leave the experiment volume."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from review_rules import BUDGETS, WEIGHTS, order, plans


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text())


def require(cond, msg):
    if not cond:
        raise ValueError(msg)


def save(target, rows):
    with target.open("w") as f:
        wr = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)


def pct(num, den):
    return round(float(num) * 100 / den, 4) if den else ""


def stats(work, cal_dir, dest, reference):
    dest.mkdir(exist_ok=True, parents=True)
    scored = load(work / "scored.json")
    seal = load(work / "sealed.json")
    require(
        scored["seal"] == sha(work / "sealed.json")
        and scored["truth"] == sha(work / "truth.npz"),
        "unsealed results",
    )
    require(
        scored["code"] == sha(Path(__file__).with_name("score_review.py")),
        "scoring script",
    )
    for base, section in [(work, "files"), (Path(__file__).parent, "code")]:
        for name, digest in seal[section].items():
            require(sha(base / name) == digest, name)
    for key, path in [("cal_rows", "GP_cal.npz"), ("calibration", "calibration.json")]:
        require(sha(cal_dir / path) == seal["identity"][key + "_sha256"], key)
    p = dict(np.load(work / "predictions.npz"))
    t = dict(np.load(work / "truth.npz"))
    picks = dict(np.load(work / "selections.npz"))
    policy = load(work / "candidate_policy.json")
    ref = np.load(cal_dir / "GP_cal.npz")["mean"]
    expected = plans(p, ref, policy["noise"])
    require(
        np.array_equal(p["ids"], picks.pop("ids"))
        and np.array_equal(t["ids"], p["ids"]),
        "sample order",
    )
    require(
        list(expected) == list(picks) == seal["policies"]
        and all(np.array_equal(expected[k], v) for k, v in picks.items()),
        "review plan",
    )
    with np.load(reference) as z:
        require(
            all(np.array_equal(z[k], p[k]) for k in ("ids", "group")),
            "historical RGB-group mismatch",
        )
    mu = p["mean"][:, 0].clip(0, 1)
    y = t["y"][:, 0]
    sd = np.sqrt(p["cov"][:, 0, 0].clip(min=0) + policy["noise"])
    q = np.array(load(cal_dir / "calibration.json")["interval"])
    lo, hi = (mu + q[:, None] * sd).clip(0, 1)
    absdiff = np.abs(mu - y)
    large = absdiff >= 0.15
    valid = np.isfinite(y)
    critical = t["critical"]
    eligible = t["eligible"]
    near = t["near_fn"] | t["near_fp"]
    far = t["far_error"]
    off = t["off_fp"]
    require(np.array_equal(critical, near | off), "critical")
    gate = mu < p["cut"]
    _, score = order(p["ids"], p["mean"], ref, WEIGHTS["all"], p["cut"])
    entry = score >= policy["entry_score"]

    def report(ix):
        ok = valid[ix]
        n = ok.sum()
        return dict(
            n=len(ix),
            critical=int(critical[ix].sum()),
            near=int(near[ix].sum()),
            near_fn=int(t["near_fn"][ix].sum()),
            near_fp=int(t["near_fp"][ix].sum()),
            off_fp=int(off[ix].sum()),
            far=int(far[ix].sum()),
            eligible=int(eligible[ix].sum()),
            eligible_hits=int((critical[ix] & eligible[ix]).sum()),
            valid_iou=int(n),
            mae=round(float(np.nanmean(absdiff[ix])), 6) if n else "",
            large_error=int(large[ix].sum()),
            coverage90_pct=pct(((y[ix] >= lo[ix]) & (y[ix] <= hi[ix])).sum(), n),
            sessions=len(set(t["session"][ix])),
            day=int((t["period"][ix] == "day").sum()),
            transition=int((t["period"][ix] == "transition").sum()),
            night=int((t["period"][ix] == "night").sum()),
        )

    rows = []
    swaps = []
    for name, ix in picks.items():
        budget, policy_name = name.split("_", 1)
        hits = critical[ix].sum()
        data = report(ix)
        rows.append(
            dict(
                policy=policy_name,
                budget=int(budget),
                hits=hits,
                precision_pct=pct(hits, len(ix)),
                recall_pct=pct(hits, critical.sum()),
                **{k: v for k, v in data.items() if k not in ("n", "critical")},
            )
        )
        if "_swap_" in name:
            base, method = policy_name.split("_swap_")
            n = len(ix) // 10
            prev = picks[budget + "_" + base]
            require(
                np.array_equal(ix[:-n], prev[:-n])
                and not np.intersect1d(ix[-n:], prev).size,
                "swap",
            )
            if method == "info":
                swaps.append(
                    dict(base=base, budget=len(ix), tail="removed", **report(prev[-n:]))
                )
            swaps.append(
                dict(base=base, budget=len(ix), tail=method, **report(ix[-n:]))
            )
    save(dest / "budgets.csv", rows)
    save(dest / "exploration.csv", swaps)
    slices = []
    for name, mask in (
        [
            ("all", np.ones(len(y), bool)),
            ("eligible", eligible),
            ("under_cut", gate),
            ("above_entry", entry),
        ]
        + [(v, t["period"] == v) for v in ("day", "transition", "night")]
        + [("group_" + str(v), p["group"] == v) for v in range(4)]
    ):
        ix = np.flatnonzero(mask)
        slices.append(
            dict(
                subset=name,
                **report(ix),
                under_cut=int(gate[ix].sum()),
                above_entry=int(entry[ix].sum()),
                entry_hits=int((entry[ix] & critical[ix]).sum()),
            )
        )
    save(dest / "slices.csv", slices)
    spatial = []
    for j, (key, truth) in enumerate(
        [("near", near), ("far", far), ("upper_hood", off)], start=1
    ):
        raw = p["mean"][:, j]
        clipped = raw.clip(0, 1)
        for mask_name, mask in [
            ("all", np.ones(len(y), bool)),
            ("positive", truth),
            ("negative", ~truth),
        ]:
            z = clipped[mask]
            spatial.append(
                dict(
                    output=key,
                    subset=mask_name,
                    n=len(z),
                    raw_below_zero=int((raw[mask] < 0).sum()),
                    shown_0_00=int((z < 0.005).sum()),
                    median=round(float(np.median(z)), 5),
                    p90=round(float(np.quantile(z, 0.9)), 5),
                    p99=round(float(np.quantile(z, 0.99)), 5),
                )
            )
    save(dest / "spatial.csv", spatial)
    shifts = []
    # Conditional on frozen memberships. Report variability under session deletion,
    # without asserting independent frame samples or filling freed slots.
    _, sess = np.unique(t["session"], return_inverse=True)
    for budget in BUDGETS:
        for ref_name in ("gate_all", "rank_all"):
            base = picks[f"{budget}_{ref_name}"]
            for k, ix in picks.items():
                if not k.startswith(f"{budget}_" + ref_name.split("_")[0] + "_"):
                    continue
                change = np.zeros(len(y), int)
                change[ix] += critical[ix]
                change[base] -= critical[base]
                per = np.bincount(sess, weights=change).astype(int)
                shifts.append(
                    dict(
                        budget=budget,
                        base=ref_name,
                        variant=k.split("_", 1)[1],
                        shared=len(np.intersect1d(ix, base)),
                        delta=int(per.sum()),
                        sessions_up=int((per > 0).sum()),
                        sessions_down=int((per < 0).sum()),
                        min_leave_one_out=int(per.sum() - per.max()),
                        max_leave_one_out=int(per.sum() - per.min()),
                    )
                )
    save(dest / "changes.csv", shifts)
    ties = []
    for key, w in WEIGHTS.items():
        ranking, scores = order(p["ids"], p["mean"], ref, w)
        for n in BUDGETS:
            value = scores[ranking[n - 1]]
            equal = scores == value
            above = scores > value
            take = int(n - above.sum())
            exp = float(critical[above].sum() + take * critical[equal].mean())
            ties.append(
                dict(
                    policy="rank_" + key,
                    budget=n,
                    cutoff=value,
                    tied=int(equal.sum()),
                    take=take,
                    expected_hits_random_tie=round(exp, 3),
                )
            )
    save(dest / "ties.csv", ties)

    print(slices[0])
    if (work / "replay/drives.json").is_file():
        stream = load(work / "replay/drives.json")
        require(
            stream["policy"] == sha(work / "candidate_policy.json")
            and stream["manifest"] == sha(work / "drive_rgb/manifest.json")
            and stream["code"] == sha(Path(__file__).with_name("replay.py")),
            "replay",
        )
        save(dest / "drives.csv", stream["results"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k in ("work", "cal_dir", "dest", "reference"):
        ap.add_argument(k, type=Path)
    stats(**vars(ap.parse_args()))
