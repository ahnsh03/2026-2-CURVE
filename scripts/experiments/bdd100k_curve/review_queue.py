"""Wait for validated feature hashes, then freeze both ranking experiments per case."""

import time
from pathlib import Path

from bddio import check, seal, sha, verify
from review_labels import fit_curves
from review_plan import CASES, Q
from review_rank import cases, rank_case


def main():
    verify(Q / "plan.done")
    roots = [
        Q / (case + "_" + name + ".done")
        for case in CASES
        for name in ("rank", "curve")
    ]
    if (Q / "rank.done").exists():
        verify(Q / "rank.done")
        for p in roots:
            verify(p)
        return
    start = time.time()
    for case in CASES:
        for name in cases(case):
            while not (Q / (name + "_inputs.done")).exists():
                check(time.time() - start < 2400, "feature preparation stalled")
                time.sleep(10)
        rank_case(case)
        fit_curves(case)
    seal(Q / "rank.done", roots, unix=time.time(), code=sha(Path(__file__)))


if __name__ == "__main__":
    main()
