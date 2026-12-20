"""Read-only access to the pinned 15K study. No network or drive writes."""
import argparse
import hashlib
import json
from pathlib import Path
import sqlite3
import struct
import subprocess
import sys
import tempfile
from contextlib import closing

import numpy as np

LOCK = '260415e2770fa0014b85c9df5315efdf2ef261b6b0b63883d577c3af89bcab79'
GP_FIT = '828f3686dc1882566670c3cf8e0a268413f73b183a425e71ec78e760adbc4921'
GP_CAL = '1dacfb67466b8740f75dcdd554799002bbf6111fde645edc139c19c767ae721b'
ROLES = ('B0', 'B0_validation', 'GP_fit', 'GP_cal', 'fixed_test', 'R1')


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text())


def options():
    parser = argparse.ArgumentParser()
    for name in ('outputs', 'runs', 'work'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--archive', required=True)
    parser.add_argument('--reader', default=sys.executable, help='Use py.exe for a Windows drive')
    parser.add_argument('--workers', type=int, default=6)
    return parser


class Study:
    def __init__(self, args):
        self.args = args
        self.source = args.outputs / 'lane_gt_40m_20261209'
        self.cache = args.runs / 'b0-40m-rd-gp-30m-15k-20261209'
        self.rgb = args.runs / 'range40-cumulative-15k-20261209/cache'
        lock = args.outputs / 'b0_40m_rd_gp_30m_15k_20261209/locked/protocol.json'
        check(sha(lock) == LOCK, lock)
        self.roles = read(lock)['roles']
        self.fit = args.outputs / 'gp22_20261219/B0/members-selected.npz'
        self.cal = self.cache / 'selectors/B0/membership.json'
        check(sha(self.fit) == GP_FIT and sha(self.cal) == GP_CAL, 'GP22 membership')
        self.selected = {'GP_fit': np.load(self.fit)['ids'].tolist(),
                         'GP_cal': read(self.cal)['GP_cal']['ids']}
        check([len(set(x)) for x in self.selected.values()] == [1912, 1000], 'GP split')
        self.locked = args.outputs / 'range40_cumulative_15k_20261209/locked'

    def rows(self, role):
        path = self.locked / (role + '.jsonl')
        spec = self.roles[role]
        check(sha(path) == spec['sha256'], path)
        with path.open() as f:
            rows = {r['id']: dict(r, index=i) for i, r in enumerate(map(json.loads, f))}
        check(len(rows) == spec['rows'], role)
        rows = [rows[k] for k in self.selected.get(role, rows)]
        uri = (self.source / 'dataset.sqlite').resolve().as_uri() + '?mode=ro&immutable=1'
        with closing(sqlite3.connect(uri)) as db:
            for r in rows:
                rgb, target, depth, h = db.execute(
                    'SELECT rgb_sha,target_sha,source_depth,depth_sha FROM frames '
                    'WHERE split=? AND sample_id=?', (r['split'], r['id'])).fetchone()
                check((rgb, target) == (r['rgb_sha'], r['target_sha']), r['id'])
                r.update(depth=depth, depth_sha=h, role=role)
        return rows


def stream(args, rows, *, rgb=False, masks=False):
    """The reader hashes originals on their own volume. Only requested bytes cross WSL."""
    script = Path(__file__).with_name('read_objects.py').read_text()
    fields = [('source_target', 'target_sha', True), ('depth', 'depth_sha', True),
              ('image', 'rgb_sha', rgb)]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'requests.txt'
        with path.open('w', encoding='ascii') as f:
            for row in rows:
                for key, digest, emit in fields:
                    print(row[key], row[digest], int(emit), file=f)
                if masks:
                    rel = row['mark_valid']
                    print(rel, ''.join(rel.split('/')[-2:]), 1, file=f)
        path_arg = str(path)
        if args.reader.endswith('.exe'):
            path_arg = subprocess.check_output(['wslpath', '-w', path_arg], text=True).strip()
        command = [args.reader, '-I', '-B', '-c', script, args.archive, path_arg]
        with subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE) as proc:
            try:
                for r in rows:
                    group = []
                    for _ in range(len(fields) + masks):
                        prefix = proc.stdout.read(4)
                        check(len(prefix) == 4, ('reader interrupted', r['id']))
                        size, = struct.unpack('<I', prefix)
                        data = proc.stdout.read(size)
                        check(len(data) == size, ('truncated', r['id']))
                        group.append(data)
                    yield (r, *group)
                check(not proc.stdout.read(1) and proc.wait() == 0, 'reader failed')
            finally:
                if proc.poll() is None:
                    proc.kill()
