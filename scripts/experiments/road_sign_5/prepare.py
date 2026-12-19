"""Build a deterministic, geographically separated five-class pilot from rounds 2 and 3."""
import argparse
import csv
import hashlib
import json
import random
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

SEED = 20261219
WEATHER = ("Sunny", "Cloudy", "Foggy", "Storm", "Rainy", "Snowy")
EPOCHS, DRAWS, BATCH = 4, 180, 8
DEV = {"0213", "0857", "1090", "1057", "1075", "1077"}
TEST = {"0748", "0978", "1087", "1104", "1150"}
PARENT = "m-v6-r4-20261202"
PARENT_SHA = "8875580401a1791d82bbaa65aba68b14e5b47d5dfe94400b34f859fc5fb77147"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(ok, message):
    if not ok:
        raise ValueError(message)


def plan(rows):
    # Shuffle without replacement within each weather/hour, continuing across epochs.
    rng = random.Random(SEED)
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row['cell']].append(i)
    check(set(groups) == set(range(144)), 'incomplete weather/hour coverage')
    schedules = [[] for _ in range(EPOCHS)]
    counts = []
    for cell in range(144):
        ids = groups[cell]
        positives = sum(rows[i]['px'] >= 100 for i in ids)
        check(positives > 0 and len(ids) <= EPOCHS * DRAWS <= 12 * len(ids),
              f'unusable coverage in {cell}')
        stream = []
        while len(stream) < EPOCHS * DRAWS:
            rng.shuffle(ids)
            stream.extend(ids)
        for e, order in enumerate(schedules):
            order.extend(stream[e*DRAWS:(e+1)*DRAWS])
        counts.append((WEATHER[cell//24], cell%24, len(ids), positives, EPOCHS*DRAWS))
    for order in schedules:
        # Interleave the 144 streams without changing order inside any stream.
        # Each group of 18 batches sees every weather/hour combination once.
        columns = [order[j:j+DRAWS] for j in range(0,len(order),DRAWS)]
        order.clear()
        for draw in zip(*columns):
            block = list(draw)
            rng.shuffle(block)
            order.extend(block)
        check(len(order) % BATCH == 0, 'incomplete batch')
    freq = Counter(i for order in schedules for i in order)
    check(len(freq) == len(rows), 'missing training rows')
    return schedules, counts, dict(sorted(Counter(freq.values()).items()))


def prepare(outputs, manifests, dest):
    import numpy as np
    from scipy.spatial import cKDTree

    audit = outputs/'we_meet_markings_20261219/pixels.csv'
    issues = outputs/'junction_dash_audit_20261207/full_release/input_issues.csv'
    db = outputs/'three_round_capture_20261206/collection.sqlite'
    with audit.open() as f:
        pixels = {r['semantic']: r for r in csv.DictReader(f)}
    with issues.open() as f:
        bad = {r['sample_id'] for r in csv.DictReader(f) if r['group'] in ('round2','round3')}
    old_rgb, old_pix = set(), set()
    for name in ('new', 'replay'):
        with (manifests/(name+'.jsonl')).open() as f:
            for line in f:
                r = json.loads(line)
                old_rgb.add(r['expected_sha256']['rgb'])
                old_pix.add(r['pixel_sha256'])
    check(len(old_rgb) == 36753, 'unexpected parent manifests')
    splits = {s: [] for s in ('train','dev','test')}
    seen, hashes = set(), set()
    with sqlite3.connect(db.resolve().as_uri()+'?mode=ro&immutable=1', uri=True) as con:
        for (payload,) in con.execute("SELECT payload FROM frames WHERE role IN ('round2','round3') ORDER BY rgb"):
            r = json.loads(payload)
            files = r['capture_files']
            sign = pixels.pop(files['Semantic'])
            h, pix = r['expected_sha256']['rgb'], r['pixel_sha256']
            check(h not in hashes and pix not in seen, 'duplicate image')
            hashes.add(h)
            seen.add(pix)
            if h in bad:
                continue
            w, hour = r['weather_id'], r['hour']
            link = r['link']
            check((int(sign['weather']), int(sign['hour']), sign['link'], sign['role']) ==
                  (w, hour, link, r['role']) and WEATHER[w] == r['weather'], 'audit mismatch')
            check(link.startswith('A2256W00') and 0 <= hour < 24, 'unexpected link or hour')
            role = 'dev' if link[-4:] in DEV else 'test' if link[-4:] in TEST else 'train'
            splits[role].append(dict(rgb=files['Intensity'], sem=files['Semantic'], sha=h,
                                     sem_sha=r['semantic_sha'], link=link, xy=r['xy'], cell=w*24+hour,
                                     px=int(sign['half_res'])))
    check(not pixels and len(seen)==40960 and len(bad)==23 and bad <= hashes, 'coverage mismatch')
    check(not (hashes & old_rgb or seen & old_pix), 'parent exposure')
    distances = {}
    for u,v in [('train','dev'),('train','test'),('dev','test')]:
        tree = cKDTree([r['xy'] for r in splits[u]])
        distance = float(tree.query([r['xy'] for r in splits[v]])[0].min())
        check(distance >= 30, 'nearby vehicle positions across splits')
        distances[u+'_'+v] = round(distance, 2)
    train = splits['train']
    schedules, counts, histogram = plan(train)
    dest.mkdir(parents=True, exist_ok=False)
    files = []
    info = {}
    for key, rows in splits.items():
        path = dest/(key+'.jsonl')
        with path.open('w') as f:
            for row in rows:
                print(json.dumps(row,separators=(',',':')),file=f)
        files.append(path)
        info[key] = dict(frames=len(rows), links=len({r['link'] for r in rows}),
                         cells=len({r['cell'] for r in rows}), ge100=sum(r['px']>=100 for r in rows),
                         no_sign=sum(r['px']==0 for r in rows))
    np.save(dest/'order.npy', np.array(schedules, dtype=np.int32))
    files.append(dest/'order.npy')
    with (dest/'balance.csv').open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(('weather','hour','unique_train','ge100','total_draws'))
        writer.writerows(counts)
    summary = dict(parent=PARENT, parent_sha=PARENT_SHA, parent_unique_rgb=len(old_rgb),
                   parent_rgb_or_pixel_overlap=0, excluded=len(bad), splits=info,
                   min_vehicle_distance_m=distances, seed=SEED, batch=BATCH,
                   epochs=EPOCHS, per_cell_per_epoch=DRAWS, steps=EPOCHS*DRAWS*144//BATCH,
                   draws=EPOCHS*DRAWS*144, exposure_histogram=histogram,
                   draws_ge100=sum(train[i]['px']>=100 for s in schedules for i in s),
                   sha256={f.name:digest(f) for f in files})
    (dest/'plan.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    args = argparse.ArgumentParser()
    for key in ('outputs','parent_manifests','dest'):
        args.add_argument(key,type=Path)
    a = args.parse_args()
    prepare(a.outputs, a.parent_manifests, a.dest)
