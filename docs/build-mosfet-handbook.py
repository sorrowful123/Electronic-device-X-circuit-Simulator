"""Rebuild the single handbook, including the five original PDF volumes.

Requires XeLaTeX with TikZ, Noto Sans/Serif CJK TC, DejaVu Sans Mono and
PyMuPDF (tested with 1.26.6). Run python3 -B docs/build-mosfet-handbook.py.
"""

from contextlib import ExitStack
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

import pymupdf as pdf


ROOT = Path(__file__).resolve().parents[1]
OTHER = ROOT / "參考用" / "other"
SOURCE = ROOT / "docs" / "mosfet-handbook.tex"
OUTPUT = OTHER / "MOSFET-compact-model-handbook.pdf"
TITLES = (
    "主文｜從四端公式回到載子物理",
    "原稿 01｜電荷片與長通道物理",
    "原稿 02｜四端推導與延伸課題",
    "原稿 03｜與 BSIM3 的第一次比較",
    "原稿 04｜飽和區的斜率",
    "原稿 05｜基板反偏與負載線",
)


def compile_text(work):
    for _ in range(2):
        subprocess.run(
            ["xelatex", "-no-shell-escape", "-halt-on-error", "-interaction=nonstopmode",
             f"-output-directory={work}", SOURCE], cwd=ROOT, check=True,
        )
    log = (work / SOURCE.with_suffix(".log").name).read_text()
    issues = re.findall(r"^.*(?:Overfull|Missing character|undefined references|"
                        r"Rerun to get cross-references right).*$", log, re.MULTILINE)
    if issues:
        raise ValueError("\n".join(issues))
    return work / SOURCE.with_suffix(".pdf").name


def copy_link(page, link, offset, count, volumes):
    # XeLaTeX reuses destination names in each document. Resolve each name
    # before merging so a reference never jumps into another volume.
    uri = link.get("uri", "")
    if uri.startswith("https://"):
        page.insert_link({"kind": pdf.LINK_URI, "from": link["from"], "uri": uri})
        return
    if uri in volumes:
        target = volumes[uri]
    elif 0 <= link.get("page", -1) < count:
        target = offset + link["page"]
    else:
        raise ValueError(f"Unresolved link on page {page.number + 1}: {link}")
    page.insert_link({"kind": pdf.LINK_GOTO, "from": link["from"],
                      "page": target, "to": pdf.Point(0, 0)})


def assemble(docs, path):
    toc, offsets = [], []
    with pdf.open() as result:
        for title, doc in zip(TITLES, docs, strict=True):
            offset = len(result)
            offsets.append(offset)
            toc.append([1, title, offset + 1])
            toc.extend([level + 1, name, number + offset]
                       for level, name, number in doc.get_toc())
            result.insert_pdf(doc, links=False)

        volumes = {f"volume:{i:02}": start for i, start in enumerate(offsets) if i}
        index = docs[0][-1].get_text().replace(" ", "")
        for start in volumes.values():
            if f"合編第{start + 1}頁起" not in index:
                raise ValueError("Update the volume page numbers in the index")
        for doc, offset in zip(docs, offsets):
            for page in doc:
                dst = result[offset + page.number]
                for link in page.get_links():
                    copy_link(dst, link, offset, len(doc), volumes)
        result.set_toc(toc, collapse=1)
        result.set_metadata({"title": "MOSFET 緊湊模型｜從四端公式回到載子物理",
                             "author": "Electronic Device × Circuit Simulator",
                             "subject": "V1.0、V1.1、自洽 PB 電荷模型與五冊研究筆記"})
        result.save(path, garbage=4, deflate=True)


def verify(docs, path):
    with pdf.open(path) as book:
        pages = 1 + SOURCE.read_text().count(r"\pg{")
        if pages != len(docs[0]) or len(book) != sum(map(len, docs)):
            raise ValueError("Unexpected page break or missing pages")
        number = links = 0
        for doc in docs:
            for original in doc:
                page = book[number]
                number += 1
                if page.get_text() != original.get_text() or not page.get_text().strip():
                    raise ValueError(f"Text mismatch on page {number}")
                if page.get_pixmap().digest != original.get_pixmap().digest:
                    raise ValueError(f"Rendering mismatch on page {number}")
                targets = page.get_links()
                if len(targets) != len(original.get_links()):
                    raise ValueError(f"Missing links on page {number}")
                for link in targets:
                    if not (0 <= link.get("page", -1) < len(book)
                            or link.get("uri", "").startswith("https://")):
                        raise ValueError(f"Invalid link on page {number}: {link}")
                links += len(targets)
        print(f"Verified {pages} + {len(book)-pages} pages, {links} links, "
              f"{len(book.get_toc())} bookmarks")


def main():
    with TemporaryDirectory(dir=OTHER) as tmp, ExitStack() as stack:
        work = Path(tmp)
        paths = [compile_text(work), *sorted(OTHER.glob("MOSFET-compact-model-notes-??.pdf"))]
        docs = [stack.enter_context(pdf.open(p)) for p in paths]
        path = work / OUTPUT.name
        assemble(docs, path)
        verify(docs, path)
        path.chmod(0o644)
        path.replace(OUTPUT)


if __name__ == "__main__":
    main()
