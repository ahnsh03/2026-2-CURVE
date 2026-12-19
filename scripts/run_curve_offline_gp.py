"""Run the default CURVE offline GP without importing any ROS or live model state."""

import sys
from pathlib import Path


def run():
    here = Path(__file__).resolve().parent
    experiments = here / "experiments"
    sys.path[:0] = [
        str(here.parent / "src"),
        str(experiments / "gp22_20261219"),
        str(experiments / "iou_first_20261219"),
        str(experiments / "quality_inputs_20261219"),
        str(experiments / "disagreement_20261219"),
    ]
    if sys.argv[1:2] == ["restore-environment"]:
        from restore_environment import main

        return main(sys.argv[2:])

    from predict22 import main

    main()


if __name__ == "__main__":
    run()
