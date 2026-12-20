"""Stdlib-only reader for use with an isolated Python on the archive host."""
import concurrent.futures
import hashlib
from pathlib import Path
import re
import struct
import sys
import time

root = Path(sys.argv[1])


def fetch(request):
    key, expected, emit = request.split()
    if not re.fullmatch(
        r'objects/sha256/[0-9a-f]{2}/[0-9a-f]{62}|'
        r'releases/project-collection-20261209/sources/(?:project-outputs|captures)/[\w/-]+\.png',
        key):
        raise ValueError(key)
    for trial in range(4):
        try:
            data = (root / key).read_bytes()
            break
        except OSError:
            if trial == 3:
                raise
            time.sleep(0.25 * 2**trial)
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError('source hash mismatch ' + expected)
    return data if emit == '1' else b''


with open(sys.argv[2], encoding='ascii') as f, concurrent.futures.ThreadPoolExecutor(6) as pool:
    while True:
        lines = f.readlines(12000)
        if not lines:
            break
        for buf in pool.map(fetch, lines):
            sys.stdout.buffer.write(struct.pack('<I', len(buf)))
            sys.stdout.buffer.write(buf)
