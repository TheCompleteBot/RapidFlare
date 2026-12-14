"""Regression checks: run the pipeline on the datasheets and compare against values read by
hand from the PDFs.

    python -m tests.test_pipeline      (or: pytest tests/)
"""
from pathlib import Path

from pipeline.catalog import build_products
from pipeline.extract import extract

DATASHEETS = Path(__file__).resolve().parent.parent / "datasheets"

# (product, catalog column, value printed in the PDF)
EXPECTED = [
    ("Jetson AGX Orin 64GB", "max_ai_performance_tops", 275),
    ("Jetson AGX Orin 64GB", "gpu_cuda_cores", 2048),            # "2,048"
    ("Jetson AGX Orin 64GB", "power_envelope_min_w", 15),        # "15–60 W"
    ("Jetson AGX Orin 64GB", "power_envelope_max_w", 60),
    ("Jetson AGX Orin 64GB", "memory_bandwidth_gb_s", 204.8),    # unit only in the attribute name
    ("Jetson Orin Nano Super Developer Kit", "max_ai_performance_super_mode_tops", 67),  # wrapped cell
    ("Jetson Orin Nano Super Developer Kit", "list_price_usd", 249),                     # summary line only
    ("EAC-2100", "power_input_min_v", 9),                         # page 1
    ("EAC-2100", "power_input_max_v", 50),
    ("EAC-2100", "poe_port_count", 2),
    ("EAC-2100", "max_ai_performance_tops", 21),                  # page 2
    ("reComputer Industrial J2012", "min_operating_temp_device_c", -20),
    ("reComputer Industrial J2012", "weight_g", 1570),            # "1,570 g"
    ("reComputer Industrial J2012", "lifecycle_status", "EOL"),
    ("reComputer Industrial J2012", "poe", True),                 # "Yes"
    ("reComputer Industrial J2012", "cellular", "5G"),            # must stay text, not the number 5
    ("Jetson Nano", "max_fp16_tflops", 0.472),                    # "472 GFLOPS FP16" in the summary
]

_products = None


def products():
    global _products
    if _products is None:
        _products = {p.name: p for p in build_products([extract(f) for f in sorted(DATASHEETS.glob("*.pdf"))])}
    return _products


def test_all_twenty_products_extracted():
    assert len(products()) == 20


def test_values_match_pdfs():
    wrong = [(name, col, products()[name].values.get(col), want)
             for name, col, want in EXPECTED if products()[name].values.get(col) != want]
    assert not wrong, wrong


def test_families():
    counts = {}
    for p in products().values():
        counts[p.family] = counts.get(p.family, 0) + 1
    assert counts == {"Modules": 12, "DevKits": 3, "Systems": 5}, counts


def test_every_value_has_a_source():
    for p in products().values():
        for f in p.facts:
            assert f.page != "" or f.method == "inferred from filename", (p.name, f.column)


def test_extraction_checks_pass():
    problems = {p.name: p.problems for p in products().values() if p.problems}
    assert not problems, problems


# ---------- family detection: edge cases simulated by editing extracted datasheets ----------
import copy

from pipeline.extract import Row

_docs = None


def docs():
    global _docs
    if _docs is None:
        _docs = [extract(f) for f in sorted(DATASHEETS.glob("*.pdf"))]
    return copy.deepcopy(_docs)


def classify(documents):
    return {p.name: p for p in build_products(documents)}


def _drop_device_type(documents, title):
    doc = next(d for d in documents if d.title == title)
    doc.rows = [r for r in doc.rows if r.attribute != "Device Type"]


def test_real_data_reasons():
    p = products()
    assert p["Jetson AGX Orin 64GB"].family_reason == "Device Type = 'System-on-Module'"
    assert p["IGX Orin 700"].family == "DevKits"  # Board Kit mapped to DevKits
    for name in ["Blox - MX1010-1", "AIB-MN33-S1", "NRU-120S", "reComputer Industrial J2012", "EAC-2100"]:
        assert p[name].family == "Systems" and "default Systems" in p[name].family_reason
        assert "REVIEW" not in p[name].family_reason  # they look like each other


def test_module_missing_device_type_is_not_called_a_system():
    documents = docs()
    _drop_device_type(documents, "Jetson Orin NX 16GB")
    p = classify(documents)["Jetson Orin NX 16GB"]
    assert p.family == "Modules", p.family_reason


def test_unknown_device_type_becomes_its_own_family():
    documents = docs()
    doc = next(d for d in documents if d.title == "Jetson Orin Nano Super Developer Kit")
    doc.rows = [Row(r.group, r.attribute, "Carrier Board" if r.attribute == "Device Type" else r.value, r.page)
                for r in doc.rows]
    assert classify(documents)["Jetson Orin Nano Super Developer Kit"].family == "Carrier Board"


def test_odd_untyped_product_defaults_to_systems_but_is_flagged():
    documents = docs()
    camera = copy.deepcopy(documents[0])
    camera.title, camera.file = "Mystery Camera X", "Mystery_Camera_X.pdf"
    camera.rows = [Row("Optics", "Sensor Resolution", "12 MP", 1), Row("Optics", "Frame Rate", "60 fps", 1),
                   Row("Identity", "Manufacturer", "Acme", 1)]
    documents.append(camera)
    p = classify(documents)["Mystery Camera X"]
    assert p.family == "Systems" and "REVIEW" in p.family_reason, p.family_reason


def test_known_limitation_devkit_without_device_type_looks_like_a_module():
    """A dev kit lists its module's specs, so by specs alone it matches Modules.
    Documented limitation: the product *type* has to come from what the document says."""
    documents = docs()
    _drop_device_type(documents, "Jetson Orin Nano Super Developer Kit")
    assert classify(documents)["Jetson Orin Nano Super Developer Kit"].family == "Modules"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
