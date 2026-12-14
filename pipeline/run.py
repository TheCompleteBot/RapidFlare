"""Run the whole pipeline in one go:  PDFs -> extract -> parse -> catalog -> Excel.

    python -m pipeline.run --in datasheets --out output/catalog.xlsx
"""
import argparse
import time
from pathlib import Path

from .catalog import build_products
from .excel import write_workbook
from .extract import extract


def run_pipeline(src="datasheets", out="output/catalog.xlsx"):
    """Run ingestion and return a summary (used by the CLI and the API)."""
    started = time.time()
    pdfs = sorted(Path(src).glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"No PDFs found in {src}")
    documents = [extract(p) for p in pdfs]
    products = build_products(documents)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    rows = write_workbook(products, out)

    families = {}
    for p in products:
        families[p.family] = families.get(p.family, 0) + 1
    return {
        "output": str(out),
        "seconds": round(time.time() - started, 2),
        "pdfs": len(pdfs),
        "products": len(products),
        "values": sum(len(p.facts) for p in products),
        "families": families,
        "checks_ok": sum(r[12] == "OK" for r in rows),
        "results": [{"product_id": p.id, "product_name": p.name, "family": p.family,
                     "family_reason": p.family_reason, "manufacturer": p.manufacturer,
                     "source_file": p.file, "values": len(p.facts), "ingestion_check": r[12]}
                    for p, r in zip(products, rows)],
    }


def main():
    ap = argparse.ArgumentParser(description="Datasheet PDFs -> one Excel catalog (no LLM).")
    ap.add_argument("--in", dest="src", default="datasheets", help="folder of datasheet PDFs")
    ap.add_argument("--out", default="output/catalog.xlsx", help="Excel file to write")
    args = ap.parse_args()
    try:
        summary = run_pipeline(args.src, args.out)
    except FileNotFoundError as e:
        raise SystemExit(str(e))

    print(f"{summary['products']} products, {summary['values']} values -> {summary['output']} "
          f"({summary['seconds']}s)")
    print("families:", summary["families"])
    print(f"ingestion check: {summary['checks_ok']}/{summary['products']} OK")
    for r in summary["results"]:
        if r["ingestion_check"] != "OK":
            print(f"  {r['product_id']} {r['product_name']}: {r['ingestion_check']}")


if __name__ == "__main__":
    main()
