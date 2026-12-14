"""Show exactly what pdfplumber extracts from a datasheet PDF, before any cleaning.

Usage: python scripts/inspect_pdf.py datasheets/<file>.pdf
"""
import sys

import pdfplumber

path = sys.argv[1]
with pdfplumber.open(path) as pdf:
    print(f"FILE: {path}")
    print(f"PAGES: {len(pdf.pages)}")
    for pno, page in enumerate(pdf.pages, 1):
        print(f"\n{'=' * 30} PAGE {pno} {'=' * 30}")
        print(f"page size: {page.width:.0f} x {page.height:.0f} pt | "
              f"words: {len(page.extract_words())} | lines: {len(page.lines)} | rects: {len(page.rects)}")

        print("\n--- 1. page.extract_text()  (plain text, reading order) ---")
        print(page.extract_text())

        tables = page.find_tables()
        print(f"\n--- 2. page.find_tables()  ->  {len(tables)} table(s) found ---")
        for t_no, t in enumerate(tables, 1):
            x0, top, x1, bottom = t.bbox
            print(f"table {t_no}: bbox=({x0:.0f}, {top:.0f}, {x1:.0f}, {bottom:.0f})  "
                  f"rows={len(t.rows)}")

        print("\n--- 3. page.extract_tables()  (rows as lists of cell strings, raw) ---")
        for t in page.extract_tables():
            for row in t:
                print(repr(row))

        print("\n--- 4. first 8 words with positions (what tables are rebuilt from) ---")
        for w in page.extract_words()[:8]:
            print(f"  x0={w['x0']:6.1f} top={w['top']:6.1f}  {w['text']!r}")
