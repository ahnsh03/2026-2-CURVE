"""Evaluate the final model once. Keep stop-line diagnosis separate from the fixed test."""

from pathlib import Path

import check_predictions
import control_gp
import eval_pair
import stop_check
import torch
from archive_input import check, read, sha
from paired_inputs import PairedInputs
from train_control import NAME, OUT


def main():
    torch.set_num_threads(2)
    net, digest = eval_pair.load_net(NAME)
    for role in ("B0_validation", "fixed_test", "road_diagnostic"):
        path = OUT / "scores" / NAME / role
        if (path / "summary.json").exists():
            info = read(path / "summary.json")
            check(
                info["checkpoint"] == digest
                and sha(path / "frames.csv") == info["frames_sha256"],
                role,
            )
        elif role == "road_diagnostic":
            stop_check.evaluate(
                stop_check.StopSet(Path("/road.csv"), root=Path("/previous")), NAME
            )
        else:
            eval_pair.evaluate(
                NAME, PairedInputs(role), net, digest, eval_pair.regions().cuda()
            )
    del net
    check_predictions.run(
        OUT, Path("/labels"), Path("/work/verified_maps.json"), names=(NAME,)
    )
    control_gp.main()


if __name__ == "__main__":
    main()
