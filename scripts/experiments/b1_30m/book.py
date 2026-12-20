"""Bundle existing diagnostic panels as a lossless, bookmarked PDF."""

import argparse
from pathlib import Path
import pymupdf
from PIL import Image
from archive_input import check, read


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("work", type=Path)
    work = parser.parse_args().work
    examples = read(work / "preview/verified.json")
    with pymupdf.open() as doc:
        toc = []
        for number, record in enumerate(examples, 1):
            png = work / f"preview/{number:02}.png"
            with Image.open(png) as img:
                w, h = img.size
            page = doc.new_page(width=w / 2, height=h / 2)
            page.insert_image(page.rect, filename=str(png))
            group = record["weather"] + " / " + record["view"]
            if not toc or (
                examples[number - 2]["view"],
                examples[number - 2]["weather"],
            ) != (record["view"], record["weather"]):
                toc.append([1, group, number])
            toc.append(
                [2, f"{number:02}  {record['criterion'].replace('_', ' ')}", number]
            )
        doc.set_toc(toc)
        doc.set_metadata(dict(title="CURVE B1 • 30 m label inspection", author="CURVE"))
        dest = work / "B1_30m_36_cases.pdf"
        doc.save(dest, garbage=4, deflate=True)
    with pymupdf.open(dest) as doc:
        check(len(doc) == 36, "page count")
        for page in doc:
            check(
                len(page.get_images()) == 1
                and page.get_pixmap(matrix=pymupdf.Matrix(0.25, 0.25)).width > 200,
                "page render",
            )
        print(dest, len(doc), "pages", dest.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
