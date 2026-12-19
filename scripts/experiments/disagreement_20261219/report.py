"""Produce numerical results and figures in a fresh report directory."""

from archive import Archive
from evaluate import evaluate
from figures import plot_all
from replay import arguments


if __name__ == "__main__":
    args = arguments()
    archive = Archive(args.runs, args.outputs)
    args.report.mkdir(parents=True, exist_ok=False)
    rounds = evaluate(archive, args.work, args.report)
    plot_all(archive, args.report, rounds)
