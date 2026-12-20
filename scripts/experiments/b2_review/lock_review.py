"""Commit the B2 R1 selections before attaching 30 m GT."""

from pathlib import Path

import numpy as np
from archive_input import check, read, sha
from build import write_json
from infer import GP, ID, LIVE, POLICY, SOURCE, WORK, environment, groups, load_gp
from review_rules import BUDGETS, SEED, WEIGHTS, entry_exit, information, order, plans


def calibration(gp):
    c = np.load(GP / "GP_cal.npz")
    ids, raw = environment("GP_cal")
    position = {k: i for i, k in enumerate(ids)}
    idx = np.array([position[k] for k in c["ids"]])
    check(
        len(set(idx)) == 1000 and str(c["checkpoint"]) == ID["checkpoint_sha256"], "cal"
    )
    cut = groups(raw[idx])["cut"]
    mean, cov = gp.predict(c["x"], observation=False)
    check(np.allclose(mean, c["mean"], atol=1e-8, rtol=1e-7), "cal mean")
    noise = float(gp.noise_variance * gp.y_scale_[0] ** 2)
    scores = order(c["ids"], mean, mean, WEIGHTS["all"], cut)[1]
    entry, exit = entry_exit(scores)
    source = read(LIVE.parent / "recording_policy.json")
    time_rules = {
        k: source[k]
        for k in (
            "consecutive_frames",
            "exit_consecutive_frames",
            "maximum_prediction_gap_seconds",
            "cooldown_seconds",
            "continuous_failure_recording",
        )
    }
    candidate = dict(
        identity=ID,
        research_only=True,
        screen=POLICY,
        **time_rules,
        calibration_rows=len(mean),
        outside_first_1000=int((idx >= 1000).sum()),
        entry_score=entry,
        exit_score=exit,
        noise=noise,
        info_p95=float(np.quantile(information(cov, noise), 0.95, method="higher")),
        automatic_training_admission=False,
        uses_online_ground_truth=False,
    )
    return c, candidate


def main():
    check(not (WORK / "sealed.json").exists(), "already sealed")
    inf = read(WORK / "inference.json")
    check(
        inf["identity"] == ID
        and inf["source"] == SOURCE["R1"]
        and inf["output"] == sha(WORK / "predictions.npz")
        and inf["code"] == sha(Path(__file__).with_name("infer.py")),
        "inference",
    )
    p = np.load(WORK / "predictions.npz")
    check(np.array_equal(p["ids"], environment("R1")[0]), "order")
    check(
        list(WEIGHTS["all"]) == POLICY["utility_weights"]
        and POLICY["cutoffs"] == [0.5, 0.7, 0.7, 0.6]
        and POLICY["beta"] == 0,
        "live parameters",
    )
    c, candidate = calibration(load_gp())
    check(not np.intersect1d(p["ids"], c["ids"]).size, "cal overlap")
    lists = plans(dict(p), c["mean"], candidate["noise"])
    for k, r in lists.items():
        check(
            len(set(r)) == len(r) == int(k.split("_")[0])
            and min(r) >= 0
            and max(r) < len(p["ids"]),
            k,
        )
    np.savez_compressed(WORK / "selections.npz", ids=p["ids"], **lists)
    write_json(WORK / "candidate_policy.json", candidate)
    write_json(
        WORK / "sealed.json",
        dict(
            identity=ID,
            weights=WEIGHTS,
            budgets=BUDGETS,
            seed=SEED,
            critical="near FN or FP, or upper/hood FP on all candidates, ambiguous support reported separately",
            secondary="far error, missed IoU by >=0.15, continuous scores and recorded-drive replay",
            policies=list(lists),
            tie="id ascending",
            replacement="10% from outside original list using marginal IoU information or random",
            files={
                k: sha(WORK / k)
                for k in (
                    "selections.npz",
                    "predictions.npz",
                    "candidate_policy.json",
                    "inference.json",
                )
            },
            code={
                k: sha(Path(__file__).with_name(k))
                for k in ("lock_review.py", "review_rules.py", "infer.py")
            },
        ),
    )
    print(
        "sealed", len(lists), "lists", candidate["entry_score"], candidate["exit_score"]
    )


if __name__ == "__main__":
    main()
