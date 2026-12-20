"""Build immutable, resumable B1 mask shards, preserving the original RGB bank by reference."""
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import hashlib
import json
from pathlib import Path
import time
import zipfile
import zlib

import cv2
import numpy as np

from archive_input import LOCK, ROLES, Study, check, options, read, sha, stream
from masks import (GRID, NAMES, PLANES, Recipe, decode, encode, grid_from_bytes,
                   grid_planes, targets)

CHUNK = 128
SCHEMA = 'b1-marking-30m-v1'


def write_json(path, content):
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(content, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)


def counts(image):
    hist = cv2.calcHist([image], [0], None, [256], [0,256]).ravel()
    check(hist[5:255].sum() == 0, 'non-class value')
    return hist[:5].astype(int).tolist() + [int(hist[255])]


def bake(item):
    recipe, (row, sem, depth, _), old = item
    s, d = decode(sem), decode(depth)
    ids = recipe.semantic(s)
    inside = recipe.inside(d, row['view'])
    check(ids.shape == (row['height'],row['width']), row['id'])
    train, evaluation = targets(ids, inside)
    planes = grid_planes(train, evaluation, old)
    check(not np.any(planes[5] & ~np.isin(planes[0], [1, 2])), 'visibility mismatch')
    train_png = encode(train)
    eval_png = encode(evaluation.astype(np.uint8)*255)
    packed = zlib.compress(planes, 1)
    check(np.array_equal(decode(train_png), train) and np.array_equal(decode(eval_png)>0, evaluation)
          and np.array_equal(grid_from_bytes(packed), planes), ('codec', row['id']))
    raw = counts(ids)
    kept = counts(train)
    check(kept[0] == raw[0] and not np.any((train > 0) & (train < 5) & ~evaluation),
          ('background', row['id']))
    mask = planes[0].copy()
    mask[planes[1]==0] = 255
    stats = dict(raw=raw, train=kept, grid=counts(mask),
                 eval_pixels=int(np.count_nonzero(evaluation)),
                 grid_eval_pixels=int(np.count_nonzero(planes[2])),
                 missing_depth_fg=int(np.count_nonzero((d == 0) & (ids > 0) & (ids < 5))))
    return train_png, eval_png, packed, stats


def manifest(study, roles):
    rows_by_role = {}
    sessions, pixels = set(), set()
    for role in roles:
        rows = study.rows(role)
        role_sessions = {r['session'] for r in rows}
        role_pixels = {r['pixel'] for r in rows}
        check(len(rows) == len(role_pixels), ('duplicate pixels', role))
        check(not sessions.intersection(role_sessions) and not pixels.intersection(role_pixels),
              ('split overlap', role))
        sessions.update(role_sessions)
        pixels.update(role_pixels)
        rows_by_role[role] = rows
    return rows_by_role


def support(study, rows):
    # Old valid masks within the image are all ones. Check their actual files, including padding.
    from masks import letterbox
    unique = {r['mark_valid']:r for r in rows if 'mark_valid' in r}
    for r, _, _, _, data in stream(study.args, list(unique.values()), masks=True):
        full = np.ones((r['height'],r['width']),np.uint8)
        check(np.array_equal(decode(data)>0, letterbox(full)>0), 'unexpected internal ignore')


class Legacy:
    """Bound cache of validated 30 m shards, with random access for GP22 membership."""
    def __init__(self, study, role):
        self.base = study.cache/'cache'/role
        self.spec = study.roles[role]
        self.arrays = OrderedDict()

    def get(self, r):
        block, index = divmod(r['index'],CHUNK)
        stem = self.base / f'{CHUNK*block:05}'
        if block not in self.arrays:
            meta = read(stem.with_suffix('.json'))
            check(meta['source']==self.spec['sha256'] and meta['protocol']==LOCK, stem)
            self.arrays[block] = meta['ids'], np.load(stem.with_suffix('.y.npy'))
            if len(self.arrays)>4:
                self.arrays.popitem(last=False)
        keys, array = self.arrays[block]
        check(keys[index] == r['id'], r['id'])
        self.arrays.move_to_end(block)
        return array[index]


def build_role(study, recipe, role, rows, root, fingerprint):
    args = study.args
    folder = root/role
    folder.mkdir(exist_ok=True)
    groups = []
    for start in range(0, len(rows), CHUNK):
        chunk = rows[start:start+CHUNK]
        dest = folder/f'{start:05}.zip'
        receipt = dest.with_suffix('.json')
        if receipt.exists():
            note = read(receipt)
            check(note['recipe']==fingerprint and note['sha256']==sha(dest)
                  and note['ids']==[r['id'] for r in chunk], receipt)
        else:
            groups.append((start, chunk, dest))
    if not groups:
        return
    support(study, rows)
    old = Legacy(study,role)
    todo = [r for _, chunk, _ in groups for r in chunk]
    started = time.monotonic()
    done = 0
    print('Starting',role,len(todo),flush=True)
    with closing(stream(args,todo)) as items, ThreadPoolExecutor(args.workers) as pool:
        for start, chunk, dest in groups:
            jobs = []
            for row in chunk:
                item = next(items)
                check(item[0]['id'] == row['id'], row['id'])
                jobs.append(pool.submit(bake, (recipe, item, old.get(row))))
            tmp = dest.with_suffix('.partial')
            records = []
            with zipfile.ZipFile(tmp,'w',zipfile.ZIP_STORED) as archive:
                for i,(r,job) in enumerate(zip(chunk,jobs)):
                    label, valid, grid, stats = job.result()
                    stem = f'{i:03}'
                    for suffix,blob in [('train.png',label),('eval_valid.png',valid),('grid.z',grid)]:
                        archive.writestr(stem+'.'+suffix,blob)
                    meta = {k:r[k] for k in ('id','split','index','view','session','rgb_sha',
                                              'pixel','target_sha','depth_sha','source_target','depth')}
                    records.append(dict(**meta,member=stem,**stats))
                archive.writestr('frames.jsonl',''.join(json.dumps(r,separators=(',',':'))+'\n' for r in records))
            tmp.replace(dest)
            with zipfile.ZipFile(dest) as z:
                check(z.testzip() is None, dest)
            write_json(dest.with_suffix('.json'),dict(recipe=fingerprint,ids=[r['id'] for r in chunk],
                                                      sha256=sha(dest),size=dest.stat().st_size))
            done += len(chunk)
            if done==len(todo) or done==CHUNK or done%(CHUNK*8)==0:
                print(time.strftime('%T'),role,done,len(todo),round(done/(time.monotonic()-started),1),'fps',flush=True)
        check(next(items, None) is None, 'excess source rows')


def main():
    parser = options()
    parser.add_argument('--destination', type=Path, required=True)
    args = parser.parse_args()
    study = Study(args)
    verified = read(args.work/'preview/verified.json')
    check(len(verified)==36 and all(m['count']>0 for m in verified), 'preview incomplete')
    recipe = Recipe(study.source/'recipe')
    root = args.destination
    root.mkdir(exist_ok=True,parents=True)
    paths = [Path(__file__).with_name(k+'.py') for k in ('build','masks','read_objects','archive_input')]
    protocol = dict(schema=SCHEMA,lock=LOCK,classes=NAMES,ignore=255,grid=GRID,planes=PLANES,
                    inputs={role:study.roles[role]['sha256'] for role in ROLES},
                    fit=sha(study.fit),cal=sha(study.cal),
                    files={p.name:sha(p) for p in paths})
    path = root/'protocol.json'
    if not path.exists():
        write_json(path,protocol)
    check(read(path)==json.loads(json.dumps(protocol)), 'incompatible destination')
    fingerprint=sha(path)
    for role, rows in manifest(study,ROLES).items():
        build_role(study, recipe, role, rows, root, fingerprint)
    print('Generation complete. Run audit.py before use.',flush=True)


if __name__ == '__main__':
    main()
