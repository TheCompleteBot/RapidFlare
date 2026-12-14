"""Step 2: turn raw cell text into typed values, by the *shape* of the value.

No attribute or unit is listed anywhere. Each value is classified as one of:
    range   "15–60 W", "9–50 V"          -> two numbers + unit
    number  "275 TOPS", "-20 °C", "2,048" -> number (+ unit)
    bool    "Yes" / "No"
    text    anything else, kept verbatim
Then a column-level rule: an attribute becomes numeric only if *every* product's value for
it has the same shape and unit. Otherwise the whole attribute stays text. This stops
look-alikes such as Cellular "5G" / "4G/LTE" or PoE "802.3af" / "802.3at" from being
misread as numbers.
"""
import re

NUM = r"-?\d[\d,]*(?:\.\d+)?"
UNIT = r"[A-Za-z°µ%][A-Za-z°µ%/]*"
RANGE_RE = re.compile(rf"({NUM})\s*[–~-]\s*({NUM})\s*({UNIT})")
NUMBER_UNIT_RE = re.compile(rf"({NUM})(\s*)({UNIT})")
NUMBER_RE = re.compile(NUM)
UNIT_IN_NAME_RE = re.compile(rf"\(({UNIT})\)\s*$")


def to_number(s):
    x = float(s.replace(",", ""))
    return int(x) if x.is_integer() else x


def slug(text):
    text = re.sub(r"\(([^)]*)\)", r" \1 ", text)
    text = text.replace("I/O", "IO").replace("/", " ").replace('"', " in ").replace("%", " pct ")
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def shape(raw):
    """Classify one value. Returns (kind, value, unit)."""
    if raw in ("Yes", "No"):
        return "bool", raw == "Yes", ""
    m = RANGE_RE.fullmatch(raw)
    if m:
        return "range", (to_number(m.group(1)), to_number(m.group(2))), m.group(3)
    m = NUMBER_UNIT_RE.fullmatch(raw)
    if m:
        glued, unit = not m.group(2), m.group(3)
        # A unit glued to the number ("25GbE") must look like a unit: 2+ chars, capitalised.
        # Rejects things like "5G" or "802.3af".
        if not glued or (len(unit) >= 2 and unit[0].isupper()):
            return "number", to_number(m.group(1)), unit
        return "text", raw, ""
    if NUMBER_RE.fullmatch(raw):
        return "number", to_number(raw), ""
    return "text", raw, ""


def column_types(all_values):
    """all_values: {attribute: [raw values across all products]} -> {attribute: (kind, unit)}"""
    types = {}
    for attribute, values in all_values.items():
        shapes = {(k, u) for k, _, u in map(shape, values)}
        types[attribute] = shapes.pop() if len(shapes) == 1 else ("text", "")
        if types[attribute][0] == "number" and not types[attribute][1]:
            m = UNIT_IN_NAME_RE.search(attribute)  # e.g. "Memory Bandwidth (GB/s)"
            types[attribute] = ("number", m.group(1) if m and _looks_like_unit(m.group(1)) else "")
    return types


def _looks_like_unit(word):
    """'GB/s', 'W', 'TOPS' are units; 'Total' or 'device' in brackets are not."""
    return "/" in word or word.isupper() or len(word) <= 3


def column_name(attribute, unit, suffix=""):
    base = slug(attribute)
    u = slug(unit)
    if suffix:
        base = f"{base}_{suffix}"
    if u and not (base.endswith("_" + u) or f"_{u}_" in base + "_"):
        base = f"{base}_{u}"
    return base


def parse(attribute, raw, kind, unit):
    """One raw value -> list of (column, value, unit), using the attribute's column type."""
    if kind == "range":
        lo, hi = shape(raw)[1]
        return [(column_name(attribute, unit, "min"), lo, unit),
                (column_name(attribute, unit, "max"), hi, unit)]
    if kind == "number":
        return [(column_name(attribute, unit), shape(raw)[1], unit)]
    if kind == "bool":
        return [(column_name(attribute, ""), raw == "Yes", "")]
    return [(column_name(attribute, ""), raw, "")]
