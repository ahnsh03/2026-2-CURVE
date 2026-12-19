"""GP_fit-only sensitivity around the locked feature winner. Does not update any selection."""

from archive import check, read
from dataset import csv_out
from iou_cv import cli, prepare, run_pool
from tune_gp import one


def ablations(source, work, args):
    chosen = read(args.report / "model.json")["selected"]
    params = chosen["params"]
    spec = chosen["spec"]
    blocks = spec.split()
    prepare(source, work)
    tests = {"selected": spec}
    for name in blocks:
        tests["remove_" + name] = " ".join(b for b in blocks if b != name)
    for alt in ("onlyN", "onlyF", "D", "MD", "NF drive"):
        tests["replace_NF_" + alt] = " ".join(alt if b == "NF" else b for b in blocks)
    jobs = [
        (
            s,
            params["kernel_mode"],
            params["length_multiplier"],
            [(params["noise_variance"], params["task_correlation"])],
        )
        for s in tests.values()
    ]
    rows = []
    for name, (r,) in zip(tests, run_pool(one, jobs, args.workers)):
        rows.append(dict(change=name, delta_mae=r["mae"] - chosen["mae"], **r))
    check(abs(rows[0]["delta_mae"]) < 1e-10, "locked score")
    csv_out(args.report / "ablation.csv", rows)


if __name__ == "__main__":
    ablations(*cli(__doc__))
