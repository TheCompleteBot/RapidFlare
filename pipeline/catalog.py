"""Step 3: turn extracted documents into catalog products.

For each product: typed values with provenance (one Fact per value), facts taken from the
summary line, a family, and a manufacturer.
"""
import re
from dataclasses import dataclass, field

from . import config
from .parse import column_types, parse, to_number


@dataclass
class Fact:
    group: str           # spec group as printed in the PDF (Power, Thermal, ...)
    spec: str            # attribute name as printed in the PDF
    raw: str             # value as printed in the PDF
    column: str          # catalog column
    value: object        # typed value
    unit: str
    page: object         # page number, or "" when not from a page
    method: str          # "pdf table" | "summary text" | "inferred from filename"


@dataclass
class Product:
    id: str
    name: str
    file: str
    pages: int
    summary: str
    tables_found: int
    table_rows: int
    problems: list
    facts: list = field(default_factory=list)
    family: str = ""
    family_reason: str = ""
    manufacturer: str = ""

    @property
    def values(self):
        """column -> value for the family sheet (the summary text itself is not a column)."""
        return {f.column: f.value for f in self.facts if f.column != "summary"}


def _summary_facts(summary, existing_columns):
    facts = []
    for group, label, column, pattern, unit, convert in config.SUMMARY_RULES:
        m = re.search(pattern, summary)
        if not m or column in existing_columns:  # a table value always wins over prose
            continue
        if convert == "number":
            value = to_number(m.group(1))
        elif convert == "fp16_tflops":
            value = round(to_number(m.group(1)) / (1000 if m.group(2) == "GFLOPS" else 1), 3)
        else:
            value = m.group(1)
        facts.append(Fact(group, label, m.group(0), column, value, unit, 1, "summary text"))
    return facts


def _similarity(a, b):
    """Jaccard: shared spec names / all spec names of the two products."""
    return len(a & b) / len(a | b) if a | b else 0.0


def classify_families(products, specs_by_id, device_type_by_id):
    """1. Device Type printed in the PDF -> its family.
    2. No Device Type, but specs clearly match a typed family -> that family.
    3. Otherwise -> the default family (Systems), flagged for review if it is unlike the others too."""
    typed = []
    for p in products:
        dt = device_type_by_id.get(p.id)
        if dt:
            p.family = config.DEVICE_TYPE_FAMILIES.get(dt, dt)
            p.family_reason = f"Device Type = '{dt}'"
            typed.append(p)

    untyped = [p for p in products if not device_type_by_id.get(p.id)]
    for p in untyped:
        best = max(typed, key=lambda q: _similarity(specs_by_id[p.id], specs_by_id[q.id]), default=None)
        score = _similarity(specs_by_id[p.id], specs_by_id[best.id]) if best else 0.0
        if best and score >= config.SIMILARITY_THRESHOLD:
            p.family = best.family
            p.family_reason = f"no Device Type; specs match {best.family} (closest: {best.name}, {score:.2f})"
        else:
            p.family = config.DEFAULT_FAMILY
            p.family_reason = f"no Device Type; unlike typed families (max {score:.2f}) -> default {config.DEFAULT_FAMILY}"

    defaulted = [p for p in untyped if p.family == config.DEFAULT_FAMILY]
    for p in defaulted:
        peers = [q for q in defaulted if q.id != p.id]
        if not peers:
            continue
        peer = max(peers, key=lambda q: _similarity(specs_by_id[p.id], specs_by_id[q.id]))
        score = _similarity(specs_by_id[p.id], specs_by_id[peer.id])
        p.family_reason += f"; closest {config.DEFAULT_FAMILY.lower()} peer: {peer.name} ({score:.2f})"
        if score < config.SIMILARITY_THRESHOLD:
            p.family_reason += " -- REVIEW: unlike the other products in this family"


def build_products(documents):
    raw_values = {}
    for doc in documents:
        for row in doc.rows:
            raw_values.setdefault(row.attribute, []).append(row.value)
    types = column_types(raw_values)

    products, specs_by_id, device_type_by_id = [], {}, {}
    for i, doc in enumerate(documents, 1):
        p = Product(id=f"P{i:03d}", name=doc.title, file=doc.file, pages=doc.pages, summary=doc.summary,
                    tables_found=doc.tables_found, table_rows=len(doc.rows), problems=list(doc.problems))
        for row in doc.rows:
            kind, unit = types[row.attribute]
            for column, value, u in parse(row.attribute, row.value, kind, unit):
                p.facts.append(Fact(row.group, row.attribute, row.value, column, value, u, row.page, "pdf table"))

        # Keep the whole summary line, so no text from the PDF is lost, plus any facts in it.
        p.facts.append(Fact("Summary", "Summary text", doc.summary, "summary", doc.summary, "", 1, "summary text"))
        p.facts += _summary_facts(doc.summary, set(p.values))

        raw_by_spec = {row.attribute: row.value for row in doc.rows}
        specs_by_id[p.id] = set(raw_by_spec) - {"Device Type"}
        device_type_by_id[p.id] = raw_by_spec.get("Device Type")

        if raw_by_spec.get("Manufacturer"):
            p.manufacturer = raw_by_spec["Manufacturer"]
        else:  # not printed in the PDF: fall back to the filename's first word, and say so
            p.manufacturer = doc.file.split("_")[0]
            p.facts.append(Fact("Identity", "Manufacturer (not in PDF)", "", "manufacturer",
                                p.manufacturer, "", "", "inferred from filename"))

        columns = [f.column for f in p.facts]
        dupes = sorted({c for c in columns if columns.count(c) > 1})
        if dupes:
            p.problems.append(f"same column filled twice: {dupes}")
        products.append(p)

    classify_families(products, specs_by_id, device_type_by_id)
    return products
