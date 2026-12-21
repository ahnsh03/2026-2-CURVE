"""Fetch BDD100K images and the TwinLiteNet+ authors' binary annotations."""

import concurrent.futures as cf
import fcntl
import hashlib
import html.parser
import json
import os
import time
import zipfile
from pathlib import Path

import requests

root = Path(os.environ["DATA"]) / "archives"
hf = "https://huggingface.co/datasets/Xing1210/bdd100k/resolve/main/bdd100k_images_100k.zip"
drive = "https://drive.usercontent.google.com/download"
det = "https://www.kaggle.com/api/v1/datasets/download/ronanjanet/bdd100k-labels"
expected = {
    "da_seg_annotations.zip": "bf2aa8185fea2c85e153215ce365321ea20a52b3ce43c4335d1e7777c72c40b8",
    "ll_seg_annotations.zip": "122050f7ae07f5e737e2d9beed8aab6eef3f99e601b768d1307e1825d2f5aeb1",
    "det20.zip": "6d979f81923ca41dfe56b00e46cfb81d8b7ec302fed1a31c764bbfe3bd8a3c13",
}
files = {
    "det20.zip": det,
    "bdd100k_images_100k.zip": hf,
    "ll_seg_annotations.zip": "1lDNTPIQj_YLNZVkksKM25CvCHuquJ8AP",
    "da_seg_annotations.zip": "1xy_DhUZRHR8yrZG3OwTQAHhYTnXn7URv",
}


class Form(html.parser.HTMLParser):
    def __init__(self):
        super().__init__()
        self.fields = {}

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "input" and "name" in a and "value" in a:
            self.fields[a["name"]] = a["value"]


def fetch(name):
    path = root / name
    lock = open(root / (name + ".lock"), "a")
    fcntl.flock(lock, fcntl.LOCK_EX)
    out = path.with_suffix(".part")
    src = files[name]
    for n in range(10):
        try:
            if path.is_file():
                break
            s = requests.Session()
            params = {}
            if src not in (hf, det):
                params = {"id": src, "export": "download"}
                with s.get(drive, params=params, stream=True, timeout=25) as r:
                    if "html" in r.headers.get("content-type", ""):
                        f = Form()
                        f.feed(r.text)
                        params.update(f.fields)
                        assert params["id"] == src
            size = out.stat().st_size if out.exists() else 0
            url = src if src in (hf, det) else drive
            with s.get(
                url,
                params=params,
                headers={"Range": f"bytes={size}-"} if size else {},
                stream=True,
                timeout=(15, 60),
            ) as r:
                print(
                    name,
                    n,
                    r.status_code,
                    r.headers.get("content-type"),
                    r.headers.get("content-length"),
                    flush=True,
                )
                if "html" in r.headers.get("content-type", ""):
                    raise ValueError("HTML response " + r.text[:90])
                r.raise_for_status()
                if size and r.status_code == 206:
                    assert r.headers["Content-Range"].startswith(f"bytes {size}-")
                else:
                    size = 0
                prev = time.monotonic()
                with open(out, "ab" if size else "wb") as target:
                    for block in r.iter_content(2**20):
                        target.write(block)
                        if time.monotonic() - prev > 25:
                            print(name, target.tell(), flush=True)
                            prev = time.monotonic()
            assert zipfile.is_zipfile(out), "invalid or incomplete zip"
            out.replace(path)
            break
        except Exception as exc:
            print(name, type(exc).__name__, str(exc).split("?")[0][:150], flush=True)
            time.sleep(min(60, 5 * 2**n))
    sha, md5 = hashlib.sha256(), hashlib.md5()
    with open(path, "rb") as fp:
        while b := fp.read(2**22):
            sha.update(b)
            md5.update(b)
    variant = {}
    if src == hf:
        assert (
            sha.hexdigest()
            == "afd149eadb49657ef5ad7bb6e9d77cc8b7927a576ee2b475b720028274e02784"
        )
        documented = "5a0359c86a0b8713adab1eee9a3041cb"
        if md5.hexdigest() != documented:
            from check_source import confirm

            if md5.hexdigest() != "c7a1d4db9af5a4691d5f6fee2a62e132":
                raise ValueError("unknown archive variant")
            variant = dict(
                official_md5=documented, official_archive_match=False, mirrors=confirm()
            )
    else:
        if sha.hexdigest() != expected[name]:
            raise ValueError(
                "Source archive differs from the recorded release: " + name
            )
    with zipfile.ZipFile(path) as z:
        print(name, len(z.namelist()), z.namelist()[:3], flush=True)
        assert z.testzip() is None
    result = dict(
        size=path.stat().st_size,
        source=src,
        sha256=sha.hexdigest(),
        md5=md5.hexdigest(),
        crc=True,
        **variant,
    )
    path.with_suffix(".json").write_text(json.dumps(result, indent=2))
    print(name, result, flush=True)


if __name__ == "__main__":
    with cf.ThreadPoolExecutor(3) as pool:
        list(pool.map(fetch, files))
