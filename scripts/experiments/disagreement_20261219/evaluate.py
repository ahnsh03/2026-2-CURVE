"""Evaluate sealed rankings, validate the December 18 reference, then export aggregates."""

import csv
from collections import defaultdict

import numpy as np
from scipy.stats import rankdata

from archive import Archive, DOCS, PARENTS, check, read, sha
from replay import arguments, verify_seal
from study import CASE_NAMES, CUT, POLICIES, REFERENCE, VARIANTS, cases, inputs, targets, thresholds

FIELDS = "NFMD"
EVENTS = ("critical", "near_fn", "near_fp", "off_fp", "far_error")
TIMES = ("prepare_s", "fit_s", "calibration_s", "inference_s")
HH = "HH_small"


def ratio(a, b):
    return float(a / b) if b else None


def corr(x, y, ranks=False):
    if len(x) < 2 or not np.ptp(x.astype(float)) or not np.ptp(y.astype(float)):
        return None
    if ranks:
        x, y = rankdata(x), rankdata(y)
    return np.corrcoef(x, y)[0, 1]


def write_csv(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: f"{v:.12g}" if isinstance(v, (float, np.floating)) else v for k, v in row.items()}
            )


def flatten(data, limits):
    h = data["hour"].astype(int)
    day = np.select([(h >= 8) & (h <= 15), (h <= 4) | (h >= 19)], ["day", "night"], default="transition")
    v = data["values"]
    return dict(
        iou=data["y"][:, 0],
        **{k: data["flags"][k] for k in EVENTS},
        **{f: x for f, x in zip(FIELDS, v.T)},
        case=cases(v, limits),
        high=(v[:, 0] > limits["n75"]) & (v[:, 1] > limits["f75"]),
        session=data["session"],
        period=day,
        environment=np.char.add(np.char.add(data["weather"], "-"), day),
        appearance=np.array(["C0", "C1", "C2", "C3", "C4", "OOD"])[data["cluster"]],
    )


def subsets(d):
    yield "all", "all", np.ones(len(d["N"]), bool)
    for kind in ("appearance", "period", "environment"):
        for name in np.unique(d[kind]):
            yield kind, name, d[kind] == name
    for case in (*CASE_NAMES, "other"):
        yield "case", case, d["case"] == case
    yield "diagnostic", "HH_any_D", d["high"]


def rates(d, mask):
    valid = mask & np.isfinite(d["iou"])
    n = mask.sum()
    row = dict(
        n=n,
        sessions=len(np.unique(d["session"][mask])),
        defined=valid.sum(),
        mean_iou=ratio(d["iou"][valid].sum(), valid.sum()),
    )
    for k in EVENTS:
        row[k] = d[k][mask].sum()
        row[k + "_rate"] = ratio(row[k], n)
    return row


def describe(d, meta, tables, limits=None):
    for kind, label, mask in subsets(d):
        group = dict(**meta, kind=kind, subset=label)
        row = rates(d, mask)
        for field in FIELDS:
            x = d[field][mask].astype(float)
            row[field + "_mean"] = x.mean() if len(x) else None
            row[field + "_std"] = x.std() if len(x) else None
            if kind == "all":
                q = np.quantile(x, [0, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1])
                names = "min p01 p05 p10 p25 p50 p75 p90 p95 p99 max".split()
                tables["distribution"].append(
                    dict(
                        **meta,
                        field=field,
                        n=len(x),
                        zero=(x == 0).sum(),
                        mean=x.mean(),
                        std=x.std(),
                        **dict(zip(names, q)),
                    )
                )
        tables["subgroups"].append(dict(**group, **row))
    pairs = [("N", "F")] + [(f, y) for f in FIELDS for y in ("iou", *EVENTS)]
    for feature, target in pairs:
        good = np.isfinite(d[target])
        x, y = d[feature][good], d[target][good]
        tables["correlations"].append(
            dict(
                **meta,
                feature=feature,
                target=target,
                n=len(x),
                pearson=corr(x, y),
                spearman=corr(x, y, True),
            )
        )
    if limits is not None:
        for f in FIELDS:
            bins = np.searchsorted(limits[f], d[f], side="left")
            for b in range(10):
                tables["deciles"].append(
                    dict(
                        **meta,
                        field=f,
                        fit_decile=b + 1,
                        upper_inclusive=limits[f][b] if b < 9 else None,
                        **rates(d, bins == b),
                    )
                )


def read_rankings(folder, parent, ids):
    results = {}
    for p in POLICIES:
        for v in VARIANTS:
            path = folder / f"{parent}-{p}-{v}.npz"
            with np.load(path) as z:
                idx = z["selected"]
                np.testing.assert_array_equal(ids[idx], z["ids"])
                selected = np.zeros(len(ids), bool)
                selected[idx] = True
                check(selected.sum() == 3000, path)
                results[p, v] = dict(
                    selected=selected,
                    mu=z["mu"],
                    rank=z["rank"],
                    **{
                        k: z[k].item()
                        for k in ("features", "active", "length", "multiplier", "eligible", *TIMES)
                    },
                )
    return results


def event_recall(d, mask, selected):
    row = dict(n=mask.sum(), reviewed=(selected & mask).sum())
    for event in EVENTS:
        e = mask & d[event]
        found = (selected & e).sum()
        row[event + "_total"] = e.sum()
        row[event + "_found"] = found
        row[event + "_recall"] = ratio(found, e.sum())
    return row


def metrics(d, results, meta, tables):
    base = results["auto", "G1-1"]["selected"]
    good = np.isfinite(d["iou"])
    y = d["iou"][good]
    masks = list(subsets(d))
    for (p, v), result in results.items():
        spec = dict(**meta, policy=p, variant=v)
        selected, mu = result["selected"], result["mu"][good]
        diff = mu - y
        events = event_recall(d, masks[0][2], selected)
        hh = event_recall(d, d["case"] == HH, selected)
        overlap = (base & selected).sum()
        row = dict(
            **spec,
            **{k: result[k] for k in ("features", "active", "length", "multiplier")},
            pool=len(base),
            reviewed=selected.sum(),
            critical_total=events["critical_total"],
            found=events["critical_found"],
            precision=events["critical_found"] / selected.sum(),
            recall=events["critical_recall"],
            defined=len(y),
            MAE=np.abs(diff).mean(),
            RMSE=np.sqrt(np.mean(diff**2)),
            spearman=corr(mu, y, True),
            overlap_28=overlap,
            overlap_rate=overlap / selected.sum(),
            **{k: val for k, val in events.items() if k.startswith(("near_", "off_", "far_"))},
            HH_small_n=hh["n"],
            HH_small_total=hh["critical_total"],
            HH_small_found=hh["critical_found"],
            HH_small_recall=hh["critical_recall"],
            eligible=result["eligible"],
            **{k: result[k] for k in TIMES},
        )
        tables["summary" if meta["round"] == "all" else "rounds"].append(row)
        for kind, label, mask in masks[1:]:
            tables["recall_by_group"].append(
                dict(**spec, kind=kind, subset=label, **event_recall(d, mask, selected))
            )


def verify_reference(rows, totals):
    """Compare every historical result before analyzing novel configurations."""
    for name, data in [("review_replay", rows), ("review_summary", totals)]:
        with (DOCS / "drivable-features-20261218" / (name + ".csv")).open() as stream:
            old = list(csv.DictReader(stream))
        for row in data:
            if row["policy"] != "auto" or row["variant"] not in REFERENCE:
                continue
            (ref,) = [
                r
                for r in old
                if r["variant"] == REFERENCE[row["variant"]]
                and r.get("round", "all") == str(row["round"])
            ]
            for key in ("pool", "reviewed", "defined", "critical_total", "found", "overlap_28"):
                check(row[key] == int(ref[key]), (name, key, row))
            np.testing.assert_allclose(row["MAE"], float(ref["MAE"]), rtol=0, atol=1e-10)
            if name == "review_summary":
                print("Reference OK", row["variant"], row["found"])


def combine(parts):
    return {k: np.concatenate([x[k] for x in parts]) for k in parts[0]}


def pool_results(parts):
    result = {}
    for key in parts[0]:
        rows = [r[key] for r in parts]
        result[key] = dict(rows[0])
        for k in ("mu", "selected"):
            result[key][k] = np.concatenate([r[k] for r in rows])
        for k in ("eligible", *TIMES):
            result[key][k] = sum(r[k] for r in rows)
        for k in ("features", "active", "length", "multiplier"):
            check(all(r[k] == rows[0][k] for r in rows), key)
    return result


def metric_weights(train, test):
    """Squared B-distance for unit moves along A's z axes, and float32 rounding diagnostics."""
    n, f, m, d = train.astype(float).std(0)
    rho = corr(train[:, 0], train[:, 1])
    mix = np.array([[0.5, 0.5], [1.0, -1.0]])
    scale = np.diag([1 / m, 1 / d]) @ mix @ np.diag([n, f])
    metric = scale.T @ scale
    ideal_fit = train[:, :2].astype(float) @ mix.T
    ideal_test = test[:, :2].astype(float) @ mix.T
    raw = train[:, 2:].astype(float)
    z = (test[:, 2:].astype(float) - raw.mean(0)) / raw.std(0)
    exact = (ideal_test - ideal_fit.mean(0)) / ideal_fit.std(0)
    return dict(
        sd_N=n,
        sd_F=f,
        sd_M=m,
        sd_D=d,
        rho=rho,
        B_NN=metric[0, 0],
        B_NF=metric[0, 1],
        B_FF=metric[1, 1],
        max_abs_rounding_z=np.max(abs(z - exact)),
    )


def high_cases(meta, d, results, groups, tables):
    """Inspect selection failures and compare with the same weather and period within round."""
    critical = d["critical"]
    hh = d["case"] == HH
    base = results["auto", "G1-1"]
    for i in np.flatnonzero(hh & critical & ~base["selected"]):
        cutoff = CUT[groups[i]]
        row = dict(
            **meta,
            index_0based=i,
            environment=d["environment"][i],
            appearance=d["appearance"][i],
            **{f: d[f][i] for f in FIELDS},
            iou=d["iou"][i],
            near_fn=int(d["near_fn"][i]),
            near_fp=int(d["near_fp"][i]),
            off_fp=int(d["off_fp"][i]),
            cutoff=cutoff,
            reason="gate" if base["mu"][i] >= cutoff else "rank",
        )
        for v in VARIANTS:
            result = results["auto", v]
            row[v] = int(result["selected"][i])
            row[v + "_mu"] = result["mu"][i]
            row[v + "_rank"] = result["rank"][i]
        tables["missed"].append(row)
    for name, high in [(HH, hh), ("HH_any_D", d["high"])]:
        for env in np.unique(d["environment"][high]):
            cell = d["environment"] == env
            focus, rest = cell & high, cell & ~high
            rate = ratio(critical[rest].sum(), rest.sum())
            tables["high_by_environment"].append(
                dict(
                    **meta,
                    subset=name,
                    environment=env,
                    n=focus.sum(),
                    critical=critical[focus].sum(),
                    other_n=rest.sum(),
                    other_critical=critical[rest].sum(),
                    other_rate=rate,
                    expected=rate * focus.sum() if rate is not None else None,
                )
            )


def paired(rounds, tables):
    """Session resampling of fixed paired hits. Never reselect using evaluation labels."""
    pairs = [("G1-2", "G1-3"), ("G2-2", "G2-3")]
    pairs += [(f"G2-{i}", f"G1-{i}") for i in range(4)]
    pairs += [
        (v, ref) for ref in ("G1-1", "G2-0") for v in VARIANTS if v != ref and (v, ref) not in pairs
    ]
    rng = np.random.default_rng(20261219)
    all_rows = []
    for k, (d, res) in enumerate(rounds, 1):
        session, inv = np.unique(d["session"], return_inverse=True)
        counts = np.bincount(inv)
        draw = rng.integers(len(session), size=(2000, len(session)))
        sampled_n = counts[draw].sum(1)
        rows = []
        for a, b in pairs:
            x = res["auto", a]["selected"]
            y = res["auto", b]["selected"]
            hit = d["critical"]
            wins, losses = (x & ~y & hit).sum(), (y & ~x & hit).sum()
            diff = (x.astype(int) - y) * hit
            per_session = np.bincount(inv, weights=diff)
            samples = per_session[draw].sum(1) * len(diff) / sampled_n
            rows.append((a, b, (x & y).sum(), wins, losses, samples))
        all_rows.append(rows)
    for k, rows in enumerate([*all_rows, None], 1):
        for i, (a, b) in enumerate(pairs):
            vals = [r[i] for r in all_rows] if rows is None else [rows[i]]
            common, wins, losses, samples = (sum(col) for col in list(zip(*vals))[2:])
            lo, hi = np.quantile(samples, [0.025, 0.975])
            tables["paired"].append(
                dict(
                    round=k if rows is not None else "all",
                    variant=a,
                    reference=b,
                    overlap=common,
                    gained=wins,
                    lost=losses,
                    delta=wins - losses,
                    session_p025=lo,
                    session_p975=hi,
                )
            )


def evaluate(archive, work, report):
    folder = work / "selections"
    base, expand = [verify_seal(folder, phase) for phase in ("baseline", "expand")]
    check(
        len(base["files"]) == 12
        and len(expand["files"]) == 36
        and base["protocol"] == expand["protocol"] == archive.digest
        and expand["baseline_sha256"] == sha(folder / "baseline.json"),
        "seals",
    )
    tables, rounds, splits = defaultdict(list), [], []
    # Validate all 48 ID lists and GT-free feature files before the first GT shard.
    for k, parent in enumerate(PARENTS, 1):
        model, split = inputs(archive, parent, work / "maps")
        spec = expand["rounds"][parent]
        rec = archive.verify(parent)
        meta = dict(round=k, parent=parent)
        tables["parent_audit"].append(
            dict(
                **meta,
                **{
                    key: rec[key]
                    for key in ("protocol", "sha256", "members", "calibration", "fit", "cal")
                },
                checkpoint=rec["parent"],
                mode=model.kernel_mode,
                feature_groups=str(model.feature_groups),
                unit_weights=bool((model.x_weight_ == 1).all()),
                active=len(model.selected_),
                multiplier=model.length_multiplier,
                length=model.length_,
                noise=model.noise_variance,
                task_correlation=model.task_correlation,
                **base["rounds"][parent],
            )
        )
        for name, part in split.items():
            check(spec["maps"][name] == part["timing"]["sha256"], name)
            tables["extraction"].append(dict(**meta, split=name, **part["timing"]))
        for row in spec["geometry"]:
            tables["geometry"].append(dict(**meta, **row))
        limits = thresholds(split["fit"]["values"])
        check(spec["limits"] == limits, parent)
        tables["cutoffs"].append(dict(**meta, **limits))
        splits.append((meta, rec, split, limits, read_rankings(folder, parent, split["eval"]["ids"])))
    for meta, rec, split, limits, results in splits:
        role = "R" + str(meta["round"])
        pack = archive.shards(meta["parent"], role, 15000, rec["parent"], truth=True)
        y, _, flags = targets(pack)
        audit = read(archive.bank / "metrics" / f"GP{meta['round']}" / "audit.json")
        base_mask = results["auto", "G1-1"]["selected"]
        check(
            audit["parent_sha256"] == rec["parent"]
            and audit["selection"] == sha(archive.bank / "selection" / f"GP{meta['round']}.json"),
            role,
        )
        for key in EVENTS:
            check(flags[key][base_mask].sum() == audit["found" if key == "critical" else key], key)
        split["eval"].update(y=y, flags=flags)
        d = flatten(split["eval"], limits)
        metrics(d, results, meta, tables)
        rounds.append((d, results))
    pooled = combine([d for d, _ in rounds])
    all_results = pool_results([r for _, r in rounds])
    total = dict(round="all", parent="pooled")
    metrics(pooled, all_results, total, tables)
    verify_reference(tables["rounds"], tables["summary"])
    for meta, rec, split, limits, results in splits:
        tables["metric_weights"].append(
            dict(**meta, **metric_weights(split["fit"]["values"], split["eval"]["values"]))
        )
        high_cases(meta, rounds[meta["round"] - 1][0], results, split["eval"]["group"], tables)
        edges = {
            f: np.quantile(x.astype(float), np.arange(1, 10) / 10)
            for f, x in zip(FIELDS, split["fit"]["values"].T)
        }
        for name, part in split.items():
            describe(flatten(part, limits), dict(**meta, split=name), tables, edges)
    describe(pooled, dict(**total, split="eval"), tables)
    paired(rounds, tables)
    for split_name in ("fit", "cal", "eval"):
        subset = [r for r in tables["extraction"] if r["split"] == split_name]
        timing = {
            k: sum(r[k] for r in subset)
            for k in ("pool_read", "used", "forward_s", "summary_s", "wall_s")
        }
        tables["extraction"].append(dict(**total, split=split_name, **timing, max_abs_d_error=0.0))
    report.mkdir(exist_ok=True, parents=True)
    for key, rows in tables.items():
        write_csv(report / (key + ".csv"), rows)
    return rounds


if __name__ == "__main__":
    args = arguments()
    evaluate(Archive(args.runs, args.outputs), args.work, args.report)
