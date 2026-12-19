"""Lock complete rankings for every sampling and policy control before evaluating GT."""

from time import perf_counter

import numpy as np
from archive import check, read, sha
from blind import digest_ids
from dataset import csv_out, raw_features, save_json, split_audit, training
from enrich import Sampling, fit, pool, sample
from fixed_check import fixed_data
from environment_fields import FIELDS, from_rgb
from iou_cv import cli, matrix
from lock_lists import fixed_cols, moments, prior_check, store_model, write
from policy22 import Choice, ranking
from pool22 import COLS, SPEC, config, x22
from sources import EVAL, FOUR
from study import cases, factors, thresholds


def plan(r):
    sampling = read(r / "fit.json")
    policy = read(r / "policy.json")
    check(policy["fit"] == sha(r / "fit.json") and sampling["columns"] == COLS, "plan")
    variants = {}
    for name, v in sampling["variants"].items():
        group = name if name in ("base", "selected") else "selected"
        for label, p in policy["profiles"][group].items():
            if group != name and label not in ("original", "optimized", "iou"):
                continue
            key = name + "__" + label
            variants[key] = dict(profile=name, rule=v, policy=p)
    for profile in ("base", "selected"):
        alternatives = {
            "transfer": policy["profiles"]["selected" if profile == "base" else "base"]["optimized"],
            "conservative": dict(
                mode="margin", a=0.80, b=0.70, c=0.60, far=0.25, off=0.50, iou=0.75, sigma=0.0
            ),
            "equal": dict(
                mode="rank", a=0.50, b=0.70, c=0.60, far=0.25, off=0.50, iou=0.50, sigma=0.0
            ),
        }
        for key, p in alternatives.items():
            variants[profile + "__" + key] = dict(
                profile=profile, rule=sampling["variants"][profile], policy=p
            )
    return variants


def frozen(r):
    return {
        f: sha(r / f)
        for f in (
            "fit.json",
            "policy.json",
            "variants.json",
            "pool.csv",
            "sampling.csv",
            "sampling_folds.csv",
            "search_base.csv",
            "search_selected.csv",
        )
    }


def build(source, work, args):
    r, out = args.report, args.out
    cfg = config()
    variants = plan(r)
    save_json(r / "variants.json", variants)
    csv_out(r / "overlap.csv", split_audit(source))
    _, fixed_ids, fixed_env, ledger = fixed_data(source, args.outputs)
    provenance = dict(
        protocol=source.digest,
        tn=sha(source.tn_cfg),
        sources=frozen(r),
        fixed=ledger,
        columns=cfg["columns"],
        files={},
    )
    lists, counts = [], []
    for m in FOUR:
        role = EVAL[m]
        digest = source.verify(m)["parent"]
        check(sha(out / f"pool-{m}.npz") == read(r / "fit.json")["pools"][m], m)
        d = pool(source, out, m)
        folder = out / m
        folder.mkdir()
        _, names, parts = training(source, work, m)
        ref = parts["cal"]
        calx = x22(ref, names)
        test, other = raw_features(source, work, m, role)
        check(names == other, m)
        np.testing.assert_array_equal(d["ids"][:1400], parts["fit"]["ids"])
        np.testing.assert_array_equal(d["x"][:1400], x22(parts["fit"], names))
        np.testing.assert_array_equal(d["y"][:1400], parts["fit"]["y"])
        cols, fixed_nf = fixed_cols(source, work, m, fixed_ids, names, False)
        test.update(from_rgb(test["env"]))
        np.testing.assert_array_equal(test["review_group"], test["group"])
        panels = {
            role: (test["ids"], test["review_group"], x22(test, names), test["nf"]),
            "fixed_test": (fixed_ids, fixed_env["review_group"], matrix(cols, SPEC), fixed_nf),
        }
        for key, (ids, group, x, nf) in panels.items():
            write(
                folder / f"{key}.npz",
                ids=ids,
                **{k: (test if key == role else fixed_env)[k] for k in FIELDS},
                x=x,
                columns=COLS,
                parent=digest,
                case=cases(factors(nf), thresholds(factors(parts["fit"]["nf"]))),
            )
        cache = {}
        for name, c in variants.items():
            policy = Choice(**c["policy"])
            rule = Sampling(**c["rule"])
            if rule not in cache:
                ix = sample(d, np.arange(len(d["member"])), rule)
                x, y = d["x"][ix], d["y"][ix]
                tag = c["profile"]
                t = perf_counter()
                gp = fit(d, ix)
                train_s = perf_counter() - t
                moments_c = moments(gp, calx)
                q = np.quantile(
                    abs(ref["y"][:, 0] - moments_c["mean"][:, 0].clip(0, 1)) / moments_c["sd"], 0.90
                )
                predictions = {}
                for key, (_, _, ex, _) in panels.items():
                    t = perf_counter()
                    z = moments(gp, ex)
                    predictions[key] = (z, perf_counter() - t)
                    write(folder / f"{key}-{tag}-moments.npz", **z, q=q)
                write(folder / f"members-{tag}.npz", ids=d["ids"][ix], kind=d["kind"][ix])
                cache[rule] = (tag, moments_c, predictions, ix, train_s, gp, q)
            tag, moments_c, predictions, ix, train_s, gp, q = cache[rule]
            profile = c["profile"]
            if name.endswith("__original"):
                y = d["y"][ix, 0]
                counts.append(
                    dict(
                        parent=m,
                        profile=profile,
                        matched=tag,
                        n=len(ix),
                        original=d["member"][ix].sum(),
                        augmented=(d["kind"][ix] != "reserve").sum(),
                        zero=(y == 0).sum(),
                        under25=(y < 0.25).sum(),
                        under50=(y < 0.50).sum(),
                        sessions=len(set(d["session"][ix])),
                        fit_s=train_s,
                    )
                )
                if profile in ("base", "selected"):
                    dest = folder / profile
                    dest.mkdir()
                    store_model(
                        dest, gp, COLS, digest, moments_c, q, panels[role][2], predictions[role][0]
                    )
            for key, (ids, group, x, _) in panels.items():
                z, elapsed = predictions[key]
                t = perf_counter()
                order = ranking(policy, z, moments_c, group, ids.argsort().argsort())
                rank_s = perf_counter() - t
                np.testing.assert_array_equal(np.sort(order), np.arange(len(ids)))
                if name == "base__original":
                    prior_check(work, m, key, "with_NF", z, order)
                write(folder / f"{key}-{name}.npz", order=order)
                lists.append(
                    dict(
                        parent=m,
                        role=key,
                        model=name,
                        moments=tag,
                        n=len(ids),
                        predict_s=elapsed,
                        rank_s=rank_s,
                        order_sha256=digest_ids(ids[order]),
                        top20_sha256=digest_ids(ids[order[: len(ids) // 5]]),
                    )
                )
        provenance["files"].update(
            {str(p.relative_to(out)): sha(p) for p in sorted(folder.rglob("*.npz"))}
        )
        print(m, len(lists), "rankings", flush=True)
    csv_out(r / "lists.csv", lists)
    csv_out(r / "membership.csv", counts)
    provenance["lists"] = sha(r / "lists.csv")
    provenance["membership"] = sha(r / "membership.csv")
    save_json(r / "seal.json", provenance)


if __name__ == "__main__":
    build(*cli(__doc__))
