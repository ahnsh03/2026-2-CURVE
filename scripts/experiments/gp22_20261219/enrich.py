"""Select enrichment on blocked GP_fit folds. Keep the kernel and the ordered 22 inputs fixed."""

from dataclasses import asdict, dataclass

import numpy as np
from archive import PARENTS, check, read, sha
from dataset import csv_out, save_json
from iou_cv import BASE, PERIODS, SpatialQualityGP, cli, partition, run_pool
from pool22 import COLS, config, load22
from scipy.stats import spearmanr
from sources import FOUR

DATA = {}
SEED = 261219


@dataclass(frozen=True)
class Sampling:
    kind: str = "baseline"
    count: int = 0
    replace: bool = False
    quota: int = 0


def pool(source, out, m):
    path = out / f"pool-{m}.npz"
    rec = read(out / f"inputs-{m}.json")
    check(
        sha(path) == rec["sha256"]
        and source.verify(m)["parent"] == rec["parent"]
        and rec["protocol"] == source.digest,
        m,
    )
    return load22(path)


def diverse(indices, d, rng):
    # Prefer the first draw from each session before using a second from the same drive.
    groups = {}
    ticket = []
    for j in rng.permutation(indices):
        key = d["session"][j]
        level = groups.get(key, 0)
        ticket.append((level, j))
        groups[key] = level + 1
    return [j for _, j in sorted(ticket, key=lambda kv: kv[0])]


def sample(d, train, rule):
    orig = train[d["member"][train]]
    if rule.kind == "baseline":
        return orig
    count = max(1, round(rule.count * len(orig) / 1400))
    rng = np.random.default_rng(SEED)
    extra = train[~d["member"][train] & d["valid"][train]]
    native = d["kind"][extra] == "reserve"
    y = d["y"][extra, 0]
    if rule.kind == "random":
        order = diverse(extra[native], d, rng)
    else:
        check(rule.kind in ("real", "mixed", "stress", "balanced", "native_quota"), rule)
        hard = diverse(extra[native & (y < 0.25)], d, rng)
        moderate = diverse(extra[native & (y >= 0.25) & (y < 0.5)], d, rng)
        augmented = diverse(extra[~native & (y < 0.25)], d, rng)
        if rule.quota:
            target = max(1, round(rule.quota * len(orig) / 1400))
            # Fill the remainder with real examples from a diverse set of sessions.
            first = hard[:target] if rule.kind == "native_quota" else hard[: target // 2]
            harder = augmented if rule.kind == "balanced" else moderate
            order = first + harder[: target - len(first)] + diverse(extra[native], d, rng)
        elif rule.kind == "real":
            order = hard + moderate
        elif rule.kind == "mixed":
            order = (
                hard[: count // 2]
                + augmented[: count // 2]
                + moderate
                + hard[count // 2 :]
                + augmented[count // 2 :]
            )
        else:
            order = augmented
    chosen = {}
    for j in order:
        chosen.setdefault(d["ids"][j], j)
        if len(chosen) == count:
            break
    supplement = np.array(list(chosen.values()), dtype=int)
    if rule.replace and len(supplement):
        # Match the row budget and retain low-quality members of the original training set.
        remove = rng.choice(orig[d["y"][orig, 0] >= 0.50], len(supplement), replace=False)
        orig = orig[~np.isin(orig, remove)]
    ix = np.r_[orig, supplement]
    check(len(set(d["ids"][ix])) == len(ix) and d["valid"][ix].all() and len(ix) <= 2500, rule)
    return ix


def fit(d, idx):
    return SpatialQualityGP(**BASE).fit(d["x"][idx], d["y"][idx])


def evaluate(rule):
    stats = []
    for m, (d, splits) in DATA.items():
        native = d["kind"] == "reserve"
        y = d["y"][:, 0]
        valid = np.isfinite(y)
        for unit, pairs in splits.items():
            mu = np.full(len(y), np.nan)
            for t, h in pairs:
                idx = sample(d, t, rule)
                check(not set(d["session"][idx]) & set(d["session"][h]), unit)
                model = fit(d, idx)
                mu[h] = model.predict_mean(d["x"][h])[:, 0].clip(0, 1)
            check(np.isfinite(mu).all(), m)
            err = abs(mu - y)
            n = valid & native
            low = n & (y < 0.25)
            syn = valid & ~native & (y < 0.25)
            avg = err[n].mean()
            period = sum(
                w * err[n & (d["period"] == p)].mean() for p, w in zip(PERIODS, (0.8, 0.1, 0.1))
            )
            real = (avg + period) / 2
            stats.append(
                dict(
                    parent=m,
                    unit=unit,
                    mae=real,
                    raw=avg,
                    period=period,
                    rmse=np.sqrt((err[n] ** 2).mean()),
                    rho=spearmanr(mu[n], y[n]).statistic,
                    low_n=int(low.sum()),
                    low_sum=err[low].sum(),
                    stress=err[syn].mean(),
                    original=err[d["member"]].mean(),
                    high=err[n & (y >= 0.25)].mean(),
                )
            )
    mean = {
        k: np.mean([r[k] for r in stats])
        for k in ("mae", "raw", "period", "rmse", "rho", "stress", "original", "high")
    }
    mean["low"] = sum(s["low_sum"] for s in stats) / sum(s["low_n"] for s in stats)
    # Natural footage dominates. Evaluate the severe tail separately, including unseen perturbations.
    score = 0.90 * mean["mae"] + 0.05 * mean["low"] + 0.05 * mean["stress"]
    return dict(**asdict(rule), score=score, **mean), stats


def develop(source, work, args):
    config()
    for m in PARENTS:
        data = pool(source, args.out, m)
        DATA[m] = (data, {k: partition(data, k) for k in ("road", "session")})
    jobs = [Sampling()] + [
        Sampling(k, n, r)
        for k in ("random", "real", "mixed", "stress")
        for n in (24, 64, 128, 192)
        for r in (True, False)
    ]
    jobs.extend(Sampling(k, n) for k in ("real", "mixed", "stress") for n in (2, 4, 8, 12, 16))
    jobs.extend(
        Sampling(k, n, False, q)
        for k in ("balanced", "native_quota")
        for n in (128, 256, 512, 768)
        for q in (4, 12, 24, 48)
    )
    jobs.extend(Sampling("random", n) for n in (256, 512, 768))
    rows, details = [], []
    for row, stats in run_pool(evaluate, jobs, args.workers):
        rows.append(row)
        details.extend(
            dict(kind=row["kind"], count=row["count"], replace=row["replace"], quota=row["quota"], **v)
            for v in stats
        )
    baseline = rows[0]
    for row in rows:
        row["eligible"] = bool(
            row["mae"] <= baseline["mae"] + 0.001 and row["original"] <= baseline["original"] + 0.001
        )
    rows.sort(key=lambda row: (row["score"], row["mae"], row["count"]))

    def params(row):
        return {k: row[k] for k in asdict(Sampling())}

    eligible = [r for r in rows if r["eligible"] and r["kind"] != "random"]
    chosen = eligible[0]
    # Use a fixed-size fit if its loss is within 0.0003 of the best score.
    if chosen["kind"] != "baseline":
        fixed = [
            r
            for r in eligible
            if r["replace"]
            and r["score"] <= chosen["score"] + 0.0003
            and r["score"] < baseline["score"]
        ]
        if fixed:
            chosen = fixed[0]
    variants = {"base": params(baseline), "selected": params(chosen)}
    for kind in ("real", "mixed", "stress"):
        variants[kind] = params(next(r for r in rows if r["kind"] == kind))
    for kind in ("balanced", "native_quota"):
        variants[kind] = params(next(r for r in rows if r["kind"] == kind))
    variants["fixed1400"] = params(next(r for r in rows if r["kind"] == "mixed" and r["replace"]))
    for kind in ("random", "real", "mixed", "stress"):
        variants["match_" + kind] = dict(
            kind=kind, count=chosen["count"] or 64, replace=chosen["replace"]
        )
    r = args.report
    csv_out(r / "sampling.csv", rows)
    csv_out(r / "sampling_folds.csv", details)
    save_json(
        r / "fit.json",
        dict(
            variants=variants,
            params=BASE,
            columns=COLS,
            protocol=source.digest,
            scores=sha(r / "sampling.csv"),
            pools={m: sha(args.out / f"pool-{m}.npz") for m in FOUR},
        ),
    )
    print("Selected", chosen, flush=True)


if __name__ == "__main__":
    develop(*cli(__doc__))
