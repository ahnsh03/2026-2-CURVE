"""Can the frozen encoder supply an appearance cue without extra forward passes?"""

import time

from bddio import R, check, read, seal, verify, write
from review_blocks import V
from review_guard import W
from review_plan import Q

J = R / "17_context"
SPEC = dict(
    type="Exploratory after 14_review and the first 16_omissions comparison; no fresh test claims.",
    purpose="Check if a single forward pass through the existing frozen Medium encoder yields evidence beyond lane confidence. Same 20% self-contained ranking, same IoU<0.25 and frozen checkpoints.",
    output="Keep unmodified lane and drivable heads. Verify original binary masks pixel by pixel against stage 14 before scoring. Model is eval mode. No weights updated.",
    aggregation="64-channel encoder output. Discard padded cell borders, retain 44 x 80. Per channel compute global mean, standard deviation, predicted-road probability weighted mean, and lane probability weighted mean. 256 -> 12 PCA from standardized fitting rows only. No time/weather/GT tags as features.",
    comparisons="11 GP vs 11+12 for IoU, 18 vs 18+12 for direct low-IoU GP and logistic. Check numeric MAE, 20% precision and complete miss recovery separately. Compare with a sparse-probability mass guard at a nominal 90% complete miss recovery. No choice of PC count by results.",
    cost="One inference, extra activation pooling. No calibration/test overlap. For B0 fresh case only that one B0; for val evaluate both. First 1400 drawn as before. PCA refit for every draw. Repeated grouped calibration on both val detectors.",
    splits="14_review fixed cases, plus all completed 15_reliability rotations. Twenty 5-fold assignments x 3 seeds. Same photos reused, ID prefix is not a verified session ID.",
    supplementary="Compare hidden errors caught in the high confidence quartile and track precision paid if allocating 10% of the fixed review slots to that group. Keep exploratory separate from unallocated main ranking.",
)


def main():
    J.mkdir(exist_ok=True)
    if (J / "plan.done").exists():
        verify(J / "plan.done")
        check(read(J / "design.json") == SPEC, "changed context protocol")
        return
    for f in (Q / "verify.done", W / "eval.done", V / "plan.done"):
        verify(f)
    write(J / "design.json", SPEC)
    seal(
        J / "plan.done",
        [J / "design.json", Q / "verify.done", W / "eval.done", V / "plan.done"],
        unix=time.time(),
    )


if __name__ == "__main__":
    main()
