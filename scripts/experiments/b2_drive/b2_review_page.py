"""Build an offline clip browser. References original JPEGs by relative path."""

import json
import re
import sys
from pathlib import Path


def export_review(session):
    root = Path(session) / "archive/events"
    data = []
    for receipt in sorted(root.glob("episode_*/clip.json")):
        clip = json.loads(receipt.read_text())
        anchors = {r["sample_id"] for r in clip["triggers"]}
        images = []
        for line in (receipt.parent / "frames.jsonl").read_text().splitlines():
            r = json.loads(line)
            if not re.fullmatch(r"frame_\d+\.jpg", r["image"]) or not re.fullmatch(
                r"episode_\d+", receipt.parent.name
            ):
                raise ValueError("unexpected clip path")
            images.append(
                [
                    receipt.parent.name + "/" + r["image"],
                    r["receiver_elapsed_seconds"],
                    r.get("estimated_iou"),
                    r.get("review_score"),
                    r["source_id"] in anchors,
                ]
            )
        if len(images) != clip["frames"]:
            raise ValueError("frame count mismatch")
        if images:
            data.append(images)
    out = root / "review.html"
    page = Path(__file__).with_name("review.html").read_text()
    out.write_text(
        page.replace(
            "/*CLIPS*/", json.dumps(data, allow_nan=False).replace("<", r"\u003c")
        )
    )
    return out


if __name__ == "__main__":
    print(export_review(sys.argv[1]))
