"""Step 4: write the catalog workbook.

Sheets:
  Products  master index: one row per product, its family, ingestion checks, links
  Modules / DevKits / Systems (+ a sheet for any other family found)
            the catalog: one row per product, only that family's columns, grouped by spec group
  Sources   every value with the PDF file, page and extraction method
"""
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from . import config

HEADER = PatternFill("solid", fgColor="1F2A44")
BAND = PatternFill("solid", fgColor="DCE3F0")
OK_FILL = PatternFill("solid", fgColor="D4EDDA")
BAD_FILL = PatternFill("solid", fgColor="F8D7DA")
WHITE_BOLD = Font(color="FFFFFF", bold=True)
LINK = Font(color="0563C1", underline="single")
ROW_LINE = Border(bottom=Side(style="thin", color="C8CDD6"))


def _write_table(ws, headers, rows, header_row=1, freeze_col="C", widths=None, max_width=40):
    for c, h in enumerate(headers, 1):
        cell = ws.cell(row=header_row, column=c, value=h)
        cell.fill, cell.font = HEADER, WHITE_BOLD
        cell.alignment = Alignment(wrap_text=True, vertical="center")
    for r, row in enumerate(rows, header_row + 1):
        for c, value in enumerate(row, 1):
            ws.cell(row=r, column=c, value=value).border = ROW_LINE
    ws.freeze_panes = f"{freeze_col}{header_row + 1}"
    ws.auto_filter.ref = f"A{header_row}:{get_column_letter(len(headers))}{header_row + len(rows)}"
    for c, h in enumerate(headers, 1):
        longest = max([len(h) * 0.8, 8] + [len(str(r[c - 1])) for r in rows if r[c - 1] is not None])
        ws.column_dimensions[get_column_letter(c)].width = (widths or {}).get(h) or min(longest + 2, max_width)


def _write_group_band(ws, headers, group_of):
    """Row 1: merged cells naming the spec group above each run of columns."""
    c = 1
    while c <= len(headers):
        group, end = group_of.get(headers[c - 1], ""), c
        while end < len(headers) and group_of.get(headers[end], "") == group:
            end += 1
        cell = ws.cell(row=1, column=c, value=group or None)
        cell.font, cell.alignment = Font(bold=True), Alignment(horizontal="center")
        for k in range(c, end + 1):
            ws.cell(row=1, column=k).fill = BAND
        if end > c:
            ws.merge_cells(start_row=1, start_column=c, end_row=1, end_column=end)
        c = end + 1


def write_workbook(products, out_path):
    # Column order: spec groups in order of first appearance, then columns in order of first appearance.
    group_rank, column_order, group_of = {}, {}, {}
    for p in products:
        for f in p.facts:
            group_rank.setdefault(f.group, len(group_rank))
            column_order.setdefault(f.column, len(column_order))
            group_of.setdefault(f.column, f.group)
    sort_key = lambda col: (group_rank[group_of[col]], column_order[col])

    wb = Workbook()
    products_ws = wb.active
    products_ws.title = "Products"

    # Family sheets
    family_row, family_cells = {}, {}
    found = {p.family for p in products}
    family_names = [f for f in config.FAMILY_ORDER if f in found] + sorted(found - set(config.FAMILY_ORDER))
    for family in family_names:
        members = [p for p in products if p.family == family]
        if not members:
            continue
        ws = wb.create_sheet(family)
        columns = sorted({c for p in members for c in p.values} - config.HIDE_IN_FAMILY_SHEET, key=sort_key)
        headers = ["product_id", "product_name"] + columns + ["source_file"]
        _write_group_band(ws, headers, group_of)
        rows = []
        for i, p in enumerate(members):
            values = p.values
            cells = [values.get(c) for c in columns]
            rows.append([p.id, p.name] + cells + [p.file])
            family_row[p.id] = (family, i + 3)
            family_cells[p.id] = sum(v is not None for v in cells)
        _write_table(ws, headers, rows, header_row=2)
        ws.row_dimensions[2].height = 42

    # Sources
    ws = wb.create_sheet("Sources")
    headers = ["product_id", "product_name", "family", "spec_group", "spec_in_pdf", "value_in_pdf",
               "catalog_column", "value", "unit", "source_file", "page", "method"]
    rows, source_rows = [], {}
    for p in products:
        start = len(rows) + 2
        for f in p.facts:
            rows.append([p.id, p.name, p.family, f.group, f.spec, f.raw, f.column, f.value, f.unit,
                         p.file, f.page, f.method])
        source_rows[p.id] = (start, len(rows) + 1)
    _write_table(ws, headers, rows, widths={"value_in_pdf": 45, "value": 45})
    for r, row in enumerate(rows, 2):
        if row[-1] != "pdf table":
            ws.cell(row=r, column=len(headers)).font = Font(italic=True, color="8A6D3B")

    # Products (master index), written last so links know their target rows
    headers = ["product_id", "product_name", "family", "family_reason", "manufacturer", "source_file",
               "pdf_pages", "tables_found", "table_rows_extracted", "facts_from_summary", "rows_in_sources",
               "values_in_family_sheet", "ingestion_check", "open_family_row", "open_sources_rows"]
    rows = []
    for p in products:
        family, frow = family_row[p.id]
        s0, s1 = source_rows[p.id]
        expected = len(set(p.values) - config.HIDE_IN_FAMILY_SHEET)
        problems = list(p.problems)
        if family_cells[p.id] != expected:
            problems.append(f"family sheet has {family_cells[p.id]} values, expected {expected}")
        summary_facts = sum(f.method == "summary text" and f.column != "summary" for f in p.facts)
        rows.append([p.id, p.name, family, p.family_reason, p.manufacturer, p.file, p.pages, p.tables_found,
                     p.table_rows, summary_facts, s1 - s0 + 1, family_cells[p.id],
                     "OK" if not problems else "CHECK: " + "; ".join(problems),
                     f"{family} row {frow}", f"Sources rows {s0}–{s1}"])
    _write_table(products_ws, headers, rows,
                 widths={"family_reason": 36, "source_file": 44, "ingestion_check": 16})
    for r, p in enumerate(products, 2):
        family, frow = family_row[p.id]
        s0, _ = source_rows[p.id]
        link = products_ws.cell(row=r, column=len(headers) - 1)
        link.hyperlink, link.font = f"#'{family}'!B{frow}", LINK
        link = products_ws.cell(row=r, column=len(headers))
        link.hyperlink, link.font = f"#'Sources'!B{s0}", LINK
        check = products_ws.cell(row=r, column=headers.index("ingestion_check") + 1)
        check.fill = OK_FILL if check.value == "OK" else BAD_FILL

    wb.save(out_path)
    return rows
