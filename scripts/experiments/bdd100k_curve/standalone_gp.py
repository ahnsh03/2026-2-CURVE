"""Reference GP worker. Only accepts calibration data and blind query inputs on stdin.
It has no project imports, ground-truth lookup, file arguments or output files.
"""

import io
import struct
import sys

import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern


def independent(x, y, query):
    ok = np.isfinite(y)
    a = x[ok]
    keep = np.std(a, axis=0) > 0
    a = a[:, keep]
    center = a.mean(axis=0)
    scale = a.std(axis=0)
    process = GaussianProcessRegressor(
        kernel=Matern(
            length_scale=2.8 * np.sqrt(a.shape[1]), length_scale_bounds="fixed", nu=1.5
        ),
        alpha=0.05,
        normalize_y=True,
        optimizer=None,
        copy_X_train=False,
    ).fit((a - center) / scale, y[ok])
    test = (query[:, keep] - center) / scale
    return np.concatenate(
        [process.predict(test[j : j + 1024]) for j in range(0, len(test), 1024)]
    )


def main():
    while raw := sys.stdin.buffer.read(8):
        size = struct.unpack("<Q", raw)[0]
        if not 1 <= size <= 4_000_000:
            raise ValueError("unexpected input length")
        data = sys.stdin.buffer.read(size)
        with np.load(io.BytesIO(data), allow_pickle=False) as a:
            if set(a.files) != {"x", "y", "proxy", "query", "ids"}:
                raise ValueError("unsupported input")
            x, y, proxy, query, ids = (
                a[k] for k in ("x", "y", "proxy", "query", "ids")
            )
        if (
            x.shape != (1400, 7)
            or y.shape != proxy.shape
            or len(y) != 1400
            or query.shape != (len(ids), 7)
        ):
            raise ValueError("check calibration/query shapes")
        scores = [
            np.clip(independent(x, y, query), 0, 1),
            -independent(x, (y < 0.25).astype(float), query),
            -independent(x, proxy.astype(float), query),
        ]
        ids = np.asarray(ids, dtype="U")
        picked = [np.lexsort((ids, s))[: len(ids) // 5] for s in scores]
        missed = np.sort(x[(x[:, 2] == 0) & np.isfinite(y), 3])
        n = (len(missed) + 1) // 10
        floor = missed[n - 1] if n else -np.inf
        group = np.where(query[:, 2] > 0, 1, np.where(query[:, 3] >= floor, 0, 2))
        picked.append(np.lexsort((ids, scores[1], group))[: len(ids) // 5])
        sys.stdout.buffer.write(scores[0].astype("<f8").tobytes())
        sys.stdout.buffer.write(np.array(picked, dtype="<i4").tobytes())
        sys.stdout.buffer.flush()


if __name__ == "__main__":
    main()
