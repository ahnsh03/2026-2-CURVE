"""Validation-only replay on individual RGB photos, never a live deployment."""

import time
from bddio import R, check, verify, write, read, seal
from medium_plan import HASHES
from review_compact import DEST
from source_protocol import SRC

ROOT = R / "29_single"
SPEC = dict(
    status="Implementation check after the 7-input analysis, not a new comparison. No deployment, driving video, or detector training.",
    scope="Same BDD val 10000 RGBs on both detectors. Single photos vs batches of 16. Never read time, weather, validation GT or auxiliary head while extracting 7 values from lane probabilities. Compare float32 sums with the original measurement code.",
    baseline="Same three 1400-label train-only choices. Reproduce historical GP7 ranks, export calibration fits separately. Access only validation feature observations until the replay ranks are fixed.",
    outputs="Check each original mask byte, changed pixels, maximum mean feature drift and GP prediction drift. Compare top-2000 list intersection, hits and recall. Do not credit inference bottleneck timing as monitor FPS.",
    weights=HASHES,
)


def main():
    ROOT.mkdir(exist_ok=True)
    if (ROOT / "plan.done").exists():
        verify(ROOT / "plan.done")
        check(read(ROOT / "design.json") == SPEC, "changed single verification")
        return
    deps = [SRC / "eval.done", DEST / "summary.done"]
    for m in deps:
        verify(m)
    write(ROOT / "design.json", SPEC)
    seal(ROOT / "plan.done", [ROOT / "design.json", *deps], unix=time.time())


if __name__ == "__main__":
    main()
