"""Step 1: read one datasheet PDF and find its parts from the page layout.

Nothing here depends on specific words in the PDF:
  - title    = the largest-font text on page 1
  - summary  = regular (non-bold) text between the title and the first table
  - tables   = detected by pdfplumber from the drawn ruling lines
  - header   = a table's first row when all of its text is bold
  - columns  = key/value tables: [group, attribute, value] or [attribute, value]
Every row keeps the page it came from.
"""
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import pdfplumber


@dataclass
class Row:
    group: str
    attribute: str
    value: str
    page: int


@dataclass
class Document:
    file: str
    title: str
    summary: str
    pages: int
    rows: list = field(default_factory=list)
    tables_found: int = 0
    problems: list = field(default_factory=list)  # anything the extraction checks caught


def _clean(cell):
    """Wrapped cells come back with line breaks: join them with single spaces."""
    return " ".join((cell or "").split())


def _is_bold(fontname):
    return "bold" in (fontname or "").lower()


def _row_is_bold(page, bbox):
    chars = [c for c in page.crop(bbox).chars if c["text"].strip()]
    return bool(chars) and all(_is_bold(c["fontname"]) for c in chars)


def _title_and_summary(page, first_table_top):
    words = page.extract_words(extra_attrs=["size", "fontname"])
    if not words:
        return "", ""
    biggest = max(w["size"] for w in words)
    title_words = [w for w in words if abs(w["size"] - biggest) < 0.5]
    title_bottom = max(w["bottom"] for w in title_words)
    summary_words = [w for w in words
                     if w["top"] > title_bottom and w["bottom"] < first_table_top
                     and not _is_bold(w["fontname"])]
    in_reading_order = lambda ws: " ".join(w["text"] for w in sorted(ws, key=lambda w: (round(w["top"]), w["x0"])))
    return in_reading_order(title_words), in_reading_order(summary_words)


def extract(path):
    path = Path(path)
    with pdfplumber.open(path) as pdf:
        first_tables = pdf.pages[0].find_tables()
        first_table_top = min((t.bbox[1] for t in first_tables), default=pdf.pages[0].height)
        title, summary = _title_and_summary(pdf.pages[0], first_table_top)
        doc = Document(file=path.name, title=title, summary=summary, pages=len(pdf.pages))
        if not title:
            doc.problems.append("no title found")

        for page_no, page in enumerate(pdf.pages, 1):
            for table in page.find_tables():
                doc.tables_found += 1
                rows = table.extract()
                if rows and _row_is_bold(page, table.rows[0].bbox):
                    rows = rows[1:]  # header row
                for cells in rows:
                    cells = [_clean(c) for c in cells]
                    if len(cells) == 3:
                        group, attribute, value = cells
                    elif len(cells) == 2:
                        group, (attribute, value) = "", cells
                    else:
                        doc.problems.append(f"p{page_no}: skipped a {len(cells)}-column row")
                        continue
                    if attribute:
                        doc.rows.append(Row(group, attribute, value, page_no))

                # Coverage check: every word printed inside the table must appear in some cell.
                printed = Counter(w["text"] for w in page.within_bbox(table.bbox).extract_words())
                captured = Counter(" ".join(_clean(c) for r in table.extract() for c in r).split())
                if printed != captured:
                    missing = list((printed - captured).elements())[:5]
                    doc.problems.append(f"p{page_no}: table text not fully captured, e.g. {missing}")

        if not doc.tables_found:
            doc.problems.append("no tables found")
    return doc
