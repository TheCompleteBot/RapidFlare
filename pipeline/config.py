"""Business configuration. Everything about PDF *structure* is detected from the layout
(see extract.py); this file only holds catalog decisions that a PDF cannot tell us."""

# Product families. The datasheet usually states its own type in the "Device Type" row;
# this only maps those printed values to sheet names. A Device Type value that is not
# listed here becomes its own family, named after the value.
DEVICE_TYPE_FAMILIES = {
    "System-on-Module": "Modules",
    "Developer Kit": "DevKits",
    "Board Kit": "DevKits",  # decision: a board kit is also a board you develop on
}
# Datasheets without a Device Type row (the partner systems) default to this family,
# unless their specs clearly match a typed family (see catalog.classify_families).
DEFAULT_FAMILY = "Systems"
# Share of spec names two products must have in common (Jaccard) to count as similar.
SIMILARITY_THRESHOLD = 0.5
FAMILY_ORDER = ["Modules", "DevKits", "Systems"]  # sheet order; unknown families go after

# Attributes that carry the same value for every row of a family sheet, so they are
# kept in Sources but not repeated as a family-sheet column.
HIDE_IN_FAMILY_SHEET = {"device_type"}

# Facts that only appear in the free-text summary line under the title.
# Free text has no structure to detect, so these are explicit patterns. This is the
# part of ingestion where an LLM would help most (outside this pipeline).
# (spec_group, label, column, regex, unit, converter)
SUMMARY_RULES = [
    ("Commercial", "List price (summary)", "list_price_usd",
     r"\$(\d[\d,]*(?:\.\d+)?)", "USD", "number"),
    ("Mechanical", "IP rating (summary)", "ip_rating",
     r"\b(IP\d\d)\b", "", "text"),
    ("Power", "Max power (summary)", "max_power_consumption_w",
     r"up to (\d+(?:\.\d+)?)\s*W\b", "W", "number"),
    ("Identity", "Lifecycle commitment (summary)", "lifecycle_until_year",
     r"lifecycle \(until (\d{4})\)", "", "number"),
    ("Identity", "Part number (summary)", "part_number",
     r"P/N ([\w-]+)", "", "text"),
    ("Performance", "FP16 performance (summary)", "max_fp16_tflops",
     r"(\d+(?:\.\d+)?)\s*(GFLOPS|TFLOPS) FP16", "TFLOPS", "fp16_tflops"),
]
