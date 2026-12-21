"""Record the four QA sheets inspected by the operator before training."""

import argparse

from bddio import C, D, read, sha, write

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--inspection", required=True)
    a = p.parse_args()
    qa = read(C / "qa_ready.json")
    if len(qa["ids"]) != 32 or len(a.inspection.strip()) < 10:
        raise ValueError("Record actual inspection findings.")
    out = dict(
        qa=sha(C / "qa_ready.json"),
        sheets=[sha(D / f"qa_{j}.jpg") for j in range(4)],
        inspection=a.inspection,
    )
    path = C / "QA_pass.json"
    if path.exists():
        if read(path) != out:
            raise FileExistsError(path)
    else:
        write(path, out)
