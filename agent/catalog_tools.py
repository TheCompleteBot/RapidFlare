"""Catalog tools: exact, deterministic lookups over output/catalog.xlsx.

The LLM decides *which* tool to call; these functions do the actual retrieval and filtering,
so numbers are never guessed. Every value returned carries its source as "file p.N".
"""
import difflib
import math
import threading
from functools import lru_cache
from pathlib import Path

import pandas as pd

CATALOG = Path(__file__).resolve().parent.parent / "output" / "catalog.xlsx"
OPS = {"==", "!=", ">=", "<=", ">", "<", "contains"}


_LOAD_LOCK = threading.Lock()


def _load():
    """Catalog tables, read once. Locked: concurrent first reads crashed openpyxl's import (observed)."""
    with _LOAD_LOCK:
        return _load_unlocked()


_load.cache_clear = lambda: _load_unlocked.cache_clear()


@lru_cache(maxsize=1)
def _load_unlocked():
    xl = pd.ExcelFile(CATALOG)
    products = pd.read_excel(xl, "Products")
    sources = pd.read_excel(xl, "Sources")
    # Excel stores TRUE/FALSE, but pandas turns a boolean column with blanks into 1.0/0.0.
    # Sources tells us which columns came from Yes/No values, so restore them as booleans.
    bool_columns = set(sources.loc[sources.value_in_pdf.isin(["Yes", "No"]), "catalog_column"])
    families = {}
    for fam in products["family"].unique():
        df = pd.read_excel(xl, fam, header=1).astype(object)  # row 1 is the spec-group band
        df = df.where(pd.notna(df), None)
        for col in bool_columns & set(df.columns):
            df[col] = [None if v is None else bool(v) for v in df[col]]
        families[fam] = df
    return products, sources, families


def _clean(v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    if hasattr(v, "item"):  # numpy scalar -> python
        v = v.item()
    if isinstance(v, float) and v.is_integer():
        return int(v)
    return v


def _cite(row):
    page = _clean(row["page"])
    if row["method"] == "inferred from filename":
        return f"{row['source_file']} (inferred from filename)"
    where = f"p.{page}" if page not in (None, "") else ""
    extra = " summary text" if row["method"] == "summary text" else ""
    return f"{row['source_file']} {where}{extra}".strip()


def _citation_for(product_id, column):
    _, sources, _ = _load()
    hit = sources[(sources.product_id == product_id) & (sources.catalog_column == column)]
    return _cite(hit.iloc[0]) if len(hit) else None


def _resolve(name_or_id):
    """Product id, exact name, substring, or closest fuzzy match -> product row (or None)."""
    products, _, _ = _load()
    q = str(name_or_id).strip().lower()
    by_id = products[products.product_id.str.lower() == q]
    if len(by_id):
        return by_id.iloc[0]
    names = products.product_name.str.lower()
    exact = products[names == q]
    if len(exact):
        return exact.iloc[0]
    contains = products[names.str.contains(q, regex=False) | pd.Series([n in q for n in names])]
    if len(contains) == 1:
        return contains.iloc[0]
    close = difflib.get_close_matches(q, list(names), n=1, cutoff=0.5)
    if close:
        return products[names == close[0]].iloc[0]
    return None


def _not_found(name):
    return {"error": f"No product matches '{name}'. Use search_products to see what exists."}


# ----------------------------------------------------------------------------- tools

def search_products(query: str) -> dict:
    """Find products by (partial) name, manufacturer, product line or family.
    Returns the best matches with their product_id, family and manufacturer."""
    products, sources, _ = _load()
    q = query.lower()
    lines = sources[sources.catalog_column == "product_line"].set_index("product_id")["value"].to_dict()
    scored = []
    for _, p in products.iterrows():
        haystack = " ".join(str(x) for x in [p.product_name, p.manufacturer, p.family, lines.get(p.product_id, "")]).lower()
        score = max(difflib.SequenceMatcher(None, q, p.product_name.lower()).ratio(),
                    1.0 if q in haystack else 0.0,
                    sum(w in haystack for w in q.split()) / max(len(q.split()), 1))
        scored.append((score, p))
    scored.sort(key=lambda x: -x[0])
    return {"matches": [{"product_id": p.product_id, "product_name": p.product_name, "family": p.family,
                         "manufacturer": p.manufacturer, "match_score": round(s, 2)}
                        for s, p in scored[:5] if s > 0.3]}


def get_product(name: str) -> dict:
    """Every spec of one product exactly as extracted, grouped by spec group, each with its
    value as printed in the PDF, the normalized value, unit and source (file + page)."""
    p = _resolve(name)
    if p is None:
        return _not_found(name)
    _, sources, _ = _load()
    rows = sources[sources.product_id == p.product_id]
    groups = {}
    for _, r in rows.iterrows():
        groups.setdefault(r.spec_group, []).append({
            "spec": r.spec_in_pdf, "column": r.catalog_column, "value_in_pdf": _clean(r.value_in_pdf),
            "value": _clean(r.value), "unit": _clean(r.unit), "source": _cite(r)})
    return {"product_id": p.product_id, "product_name": p.product_name, "family": p.family,
            "manufacturer": p.manufacturer, "specs": groups}


def list_specs(family: str = "") -> dict:
    """Which spec columns exist (per family), with value type, unit and example values,
    so filters use real column names. family: Modules, DevKits, Systems, or empty for all."""
    _, sources, families = _load()
    fams = [family] if family in families else list(families)
    out = {}
    for fam in fams:
        df = families[fam]
        cols = {}
        for col in df.columns:
            if col in ("product_id", "product_name", "source_file"):
                continue
            vals = [_clean(v) for v in df[col] if _clean(v) is not None]
            if not vals:
                continue
            kind = "boolean" if all(isinstance(v, bool) for v in vals) else \
                   "number" if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals) else "text"
            unit = sources[sources.catalog_column == col]["unit"].dropna()
            cols[col] = {"type": kind, "unit": unit.iloc[0] if len(unit) else "",
                         "products_with_value": len(vals), "examples": sorted({str(v) for v in vals})[:4]}
        out[fam] = cols
    if family and family not in families:
        out["note"] = f"Unknown family '{family}'. Families: {list(families)}"
    return out


def _matches(value, op, target):
    if value is None:
        return None  # unknown: the datasheet does not state it
    if op == "contains":
        return str(target).lower() in str(value).lower()
    if isinstance(value, bool) or isinstance(target, bool):
        value = str(value).lower() in ("true", "1", "yes")
        target = str(target).lower() in ("true", "1", "yes")
    elif isinstance(value, (int, float)):
        try:
            target = float(target)
        except (TypeError, ValueError):
            return False
    else:
        value, target = str(value).lower(), str(target).lower()
    return {"==": value == target, "!=": value != target, ">=": value >= target, "<=": value <= target,
            ">": value > target, "<": value < target}[op]


def find_products(filters: list[dict], family: str = "") -> dict:
    """Exact filtering. filters: list of {"column": <spec column>, "op": one of
    ==, !=, >=, <=, >, <, contains, "value": <number/text/true/false>}.
    family: Modules, DevKits, Systems, or empty to search all families.
    Products whose datasheet does not state a filtered spec are listed separately as 'unknown',
    never silently dropped or included."""
    _, _, families = _load()
    bad = [f for f in filters if f.get("op") not in OPS]
    if bad:
        return {"error": f"Unsupported op in {bad}. Use one of {sorted(OPS)}."}
    fams = [family] if family in families else list(families)
    known_cols = set().union(*(set(families[f].columns) for f in fams))
    missing_cols = [f["column"] for f in filters if f["column"] not in known_cols]
    if missing_cols:
        return {"error": f"Unknown column(s) {missing_cols}. Call list_specs to see valid columns."}
    matches, unknown = [], []
    for fam in fams:
        df = families[fam]
        for _, row in df.iterrows():
            results, details = [], {}
            for f in filters:
                v = _clean(row.get(f["column"])) if f["column"] in df.columns else None
                results.append(_matches(v, f["op"], f["value"]))
                details[f["column"]] = {"value": v, "source": _citation_for(row.product_id, f["column"]) if v is not None else None}
            item = {"product_id": row.product_id, "product_name": row.product_name, "family": fam,
                    "lifecycle_status": _clean(row.get("lifecycle_status")), "values": details}
            if all(r is True for r in results):
                matches.append(item)
            elif not any(r is False for r in results):
                unknown.append(item)  # nothing failed, but at least one spec is not stated
    return {"filters": filters, "families_searched": fams, "matches": matches,
            "unknown_not_stated_in_datasheet": unknown}


def compare_products(names: list[str]) -> dict:
    """Side-by-side comparison of 2-4 products: every spec at least one of them states,
    marking which specs differ. Each value has its source (file + page)."""
    resolved = [(_resolve(n), n) for n in names]
    missing = [n for p, n in resolved if p is None]
    if missing:
        return _not_found(", ".join(missing))
    _, sources, _ = _load()
    rows = {}
    for p, _ in resolved:
        for _, r in sources[(sources.product_id == p.product_id) & (sources.catalog_column != "summary")].iterrows():
            rows.setdefault(r.catalog_column, {"spec": r.spec_in_pdf, "unit": _clean(r.unit)})[p.product_name] = {
                "value": _clean(r.value), "source": _cite(r)}
    table = []
    for col, d in rows.items():
        vals = [d.get(p.product_name, {}).get("value") for p, _ in resolved]
        table.append({"column": col, **d, "differs": len({str(v) for v in vals}) > 1})
    table.sort(key=lambda r: not r["differs"])
    return {"products": [p.product_name for p, _ in resolved], "comparison": table}


def find_alternatives(name: str, only_active: bool = False, top_n: int = 3) -> dict:
    """Products most similar to the given one in capability (same family), ranked by Gower
    similarity over the specs both state: numbers by closeness within the family's range,
    text by exact match. Use for 'what can replace X' or 'something like X'.
    only_active: exclude products whose lifecycle status is EOL."""
    p = _resolve(name)
    if p is None:
        return _not_found(name)
    _, _, families = _load()
    df = families[p.family]
    cols = [c for c in df.columns if c not in ("product_id", "product_name", "source_file")]
    target = df[df.product_id == p.product_id].iloc[0]
    ranges = {}
    for c in cols:
        nums = [_clean(v) for v in df[c] if isinstance(_clean(v), (int, float)) and not isinstance(_clean(v), bool)]
        if nums:
            ranges[c] = (max(nums) - min(nums)) or 1
    scored = []
    for _, row in df.iterrows():
        if row.product_id == p.product_id:
            continue
        if only_active and str(_clean(row.get("lifecycle_status"))).upper() == "EOL":
            continue
        sims, diffs = [], []
        for c in cols:
            a, b = _clean(target[c]), _clean(row[c])
            if a is None or b is None:
                continue
            if c in ranges and not isinstance(a, bool):
                s = 1 - abs(a - b) / ranges[c]
            else:
                s = float(str(a) == str(b))
            sims.append(s)
            if s < 1:
                diffs.append({"column": c, p.product_name: a, row.product_name: b})
        if sims:
            scored.append((sum(sims) / len(sims), len(sims), row, diffs))
    scored.sort(key=lambda x: -x[0])
    return {"reference": p.product_name, "family": p.family,
            "reference_lifecycle": _clean(target.get("lifecycle_status")),
            "alternatives": [{"product_name": r.product_name, "product_id": r.product_id,
                              "similarity": round(s, 2), "specs_compared": n,
                              "lifecycle_status": _clean(r.get("lifecycle_status")),
                              "key_differences": d[:8]} for s, n, r, d in scored[:top_n]]}


TOOLS = [search_products, get_product, list_specs, find_products, compare_products, find_alternatives]
