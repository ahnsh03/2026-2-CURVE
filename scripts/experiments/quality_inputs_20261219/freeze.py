"""Choose recipes exclusively on development data, freeze definitions and controls before ranking."""

import argparse

from archive import check, read, sha
from blind import code
from dataset import csv_out, save_json
from designs import expand, views
from search import summary
from sources import setup


def ranking(work):
    current = summary(read(work / "dev-compact.json"))
    road = summary(read(work / "dev-roads.json"))
    lookup = {r["spec"]: r for r in current}
    rows = []
    for rb in road:
        spec = rb["spec"]
        r = lookup[spec]
        # Reserve panels use the same model in both searches. Only CV folds change.
        for panel in ("dev80", "dev"):
            for metric in ("mae", "hits"):
                key = panel + "_" + metric
                check(abs(r[key] - rb[key]) < 1.0e-10, key)
        out = {k: r[k] for k in ("spec", "features", "passes")}
        for k in ("mae_gain_pct", "hit_gain_pct", "score"):
            out[k] = (r[k] + rb[k]) / 2
            out["session_" + k] = r[k]
            out["road_" + k] = rb[k]
        rows.append(out)
    return sorted(rows, key=lambda r: (-r["score"], r["features"], r["spec"])), current


def recipes(work):
    ranked, all_rows = ranking(work)

    def best(passes, limit=99):
        options = [
            r
            for r in ranked
            if r["passes"] in passes
            and r["features"] <= limit
            and min(r["mae_gain_pct"], r["hit_gain_pct"]) > 0
        ]
        if not options:
            options = [r for r in ranked if r["passes"] in passes and r["features"] <= limit]
        return options[0]["spec"]

    result = {}

    def put(name, spec, length="auto", role="comparison"):
        cols = list(expand(spec))
        for k, cfg in result.items():
            if set(cfg["columns"]) == set(cols) and cfg["length"] == length:
                return k
        result[name] = dict(role=role, spec=spec, length=length, views=views(spec), columns=cols)
        return name

    for k, spec in [
        ("old28", "original"),
        ("base25", "base"),
        ("old26", "base D"),
        ("old27NF", "base NF"),
    ]:
        put(k, spec, role="baseline")
    primary = best([1], 28)
    put("single", primary, role="primary")
    put("double", best([2]), role="additional_view")
    put("multi", best([3, 4]), role="additional_views")
    put("small", best([1], 12), role="small")
    put("session_best", next(r["spec"] for r in all_rows if r["passes"] == 1), role="session")
    put("with_H", primary + " H", role="confidence")
    put("with_lightY", primary + " lightY", role="additional_view")
    for passes, key in [([1], "hits"), ([2, 3, 4], "hits_extra")]:
        positive = [r for r in ranked if r["passes"] in passes and r["mae_gain_pct"] > 0]
        put(key, max(positive, key=lambda r: r["hit_gain_pct"])["spec"], role="critical")
    for passes, key in [([1], "append"), ([2], "append_extra")]:
        opt = next(
            r
            for r in all_rows
            if r["passes"] in passes
            and r["spec"].startswith("base ")
            and r["spec"] not in ("base D", "base NF")
        )
        put(key, opt["spec"], role="add_to_25")
    # Fixed mechanistic ladder for the near and far confidence plus spatial evidence.
    for k, spec in [
        ("soft_only", "A S"),
        ("soft_rgb", "L A S H P"),
        ("evidence", "L A S H P U classes LR Y"),
        ("evidence_NF", "L A S H P U classes LR Y sky NF"),
    ]:
        put(k, spec, role="ladder")
    # Each ablation is relative to single, including alternative disagreement encodings.
    controls = {}
    for b in primary.split():
        rest = " ".join(k for k in primary.split() if k != b)
        if rest:
            controls["drop_" + b] = put("drop_" + b, rest, role="ablation")
    clean = " ".join(b for b in primary.split() if b not in ("NF", "D", "drive"))
    for k, addon in [("no_drive", ""), ("with_D", " D"), ("with_NF", " NF"), ("with_area", " drive")]:
        controls[k] = put(k, clean + addon, role="drivable")
    for v in ("flip", "shift", "light"):
        put("plus_" + v, primary + " " + v + " " + v + "T", role="paired_view")
    for key in ("base25", "single", "double"):
        put("fixed_" + key, result[key]["spec"], length="fixed", role="fixed")
    return result, controls, ranked


if __name__ == "__main__":
    source, work, args = setup(argparse.ArgumentParser(description=__doc__))
    configs, controls, board = recipes(work)
    development = {
        k: sha(work / ("dev-" + k + ".json")) for k in ("start", "extend", "compact", "roads")
    }
    data = dict(
        protocol=source.digest,
        tn_protocol=sha(source.tn_cfg),
        code=code(),
        development=development,
        primary="single",
        reference="base25",
        budgets_pct=[5, 10, 15, 20, 25, 30, 40],
        controls=controls,
        recipes=configs,
    )
    csv_out(work / "ranking.csv", board)
    save_json(work / "plan.json", data)
    for k, cfg in configs.items():
        print(k, len(cfg["columns"]), cfg["spec"])
