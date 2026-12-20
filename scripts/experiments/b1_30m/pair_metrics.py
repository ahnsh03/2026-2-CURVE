"""Count pixels on the native model grid and reproduce the frozen 18-environment metric."""

from collections import Counter, defaultdict

import numpy as np

from archive_input import check


def part(hour):
    return (
        "day"
        if 8 <= hour <= 15
        else ("night" if hour < 5 or hour >= 19 else "transition")
    )


def metrics(tp, fp, fn):
    tp, fp, fn = map(int, (tp, fp, fn))
    # Empty GT makes recall and IoU uninformative. Preserve the raw FP count.
    return dict(
        tp=tp,
        fp=fp,
        fn=fn,
        iou=tp / (tp + fp + fn) if tp + fn else None,
        recall=tp / (tp + fn) if tp + fn else None,
        precision=tp / (tp + fp) if tp + fp else None,
    )


def aggregate(rows, head):
    c = np.array([[r[head + "_" + k] for k in ("tp", "fp", "fn")] for r in rows])
    pos = c[:, 0] + c[:, 2] > 0
    fp = c[:, 1] > 0
    return dict(
        **metrics(*c.sum(0)),
        positive_frames=int(pos.sum()),
        missed_positive_frames=int(np.sum(pos & (c[:, 0] == 0))),
        false_alarm_frames=int(np.sum(fp & ~pos)),
        false_alarm_pixels=int(c[~pos, 1].sum()),
    )


def balanced(rows):
    """Pool pixels in 5-frame road/weather/hour cells first, then average IoU."""
    bins = defaultdict(list)
    for row in rows:
        key = (row["road"], row["weather"], int(row["hour"]))
        bins[key].append(row)
    check(
        len(bins) == 432 and all(len(v) == 5 for v in bins.values()),
        "expected 432 matched cells",
    )
    check(len({r["id"] for r in rows}) == 2160, "duplicate evaluation ID")
    roads = {k[0] for k in bins}
    weather = {k[1] for k in bins}
    check(
        len(roads) == 3
        and len(weather) == 6
        and {k[2] for k in bins} == set(range(24)),
        "factorial grid",
    )
    groups = defaultdict(list)
    by_road = defaultdict(list)
    cells = []
    for (road, w, hour), v in sorted(bins.items()):
        data = aggregate(v, "lane")
        check(data["iou"] is not None, "no lane support in cell")
        groups[w, part(hour)].append(data["iou"])
        by_road[road].append(data["iou"])
        cells.append(dict(road=road, weather=w, hour=hour, **data))
    check(
        Counter(len(v) for v in groups.values()) == {18: 6, 24: 6, 30: 6},
        "daypart coverage",
    )
    env = {f"{w}_{ph}": float(np.mean(v)) for (w, ph), v in groups.items()}
    worst = sorted(env, key=env.get)[:4]
    return dict(
        mean18=float(np.mean(list(env.values()))),
        worst4=float(np.mean([env[k] for k in worst])),
        worst_names=worst,
        environment=env,
        daypart={
            ph: float(np.mean([env[w + "_" + ph] for w in sorted(weather)]))
            for ph in ("day", "transition", "night")
        },
        weather={
            w: float(
                np.mean([env[w + "_" + ph] for ph in ("day", "transition", "night")])
            )
            for w in sorted(weather)
        },
        road432={k: float(np.mean(v)) for k, v in by_road.items()},
        mean432=float(np.mean([x["iou"] for x in cells])),
    ), cells


def background(rows):
    result = {}
    for zone in ("upper", "hood", "combined"):
        fp = np.array([r[zone + "_fp"] for r in rows])
        n = sum(r[zone + "_bg"] for r in rows)
        outside = sum(r[zone + "_outside_fp"] for r in rows)
        result[zone] = dict(
            known_background=n,
            fp=int(fp.sum()),
            outside_eval_fp=outside,
            fp_per_million=float(fp.sum() * 1e6 / n) if n else None,
            any_frames=int((fp > 0).sum()),
            frames_ge100=int((fp >= 100).sum()),
        )
    return result
