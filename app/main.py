"""FastAPI backend for testing the demo: ingestion pipeline + catalog viewer + LangGraph chat.

    .venv/bin/uvicorn app.main:app --reload      ->  http://127.0.0.1:8000
"""
import math
import re
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from agent import catalog_tools
from pipeline.extract import extract
from pipeline.run import run_pipeline

ROOT = Path(__file__).resolve().parent.parent
DATASHEETS = ROOT / "datasheets"
CATALOG = ROOT / "output" / "catalog.xlsx"
STATIC = Path(__file__).resolve().parent / "static"

app = FastAPI(title="Rapidflare demo: NVIDIA Marketplace product agent")


def _pdf_path(name: str) -> Path:
    """Only plain file names inside datasheets/ (no path traversal)."""
    if not re.fullmatch(r"[\w.\- ]+\.pdf", name, flags=re.I):
        raise HTTPException(400, "Invalid PDF name")
    path = DATASHEETS / name
    if not path.exists():
        raise HTTPException(404, f"{name} not found")
    return path


def _jsonable(v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    if hasattr(v, "item"):
        v = v.item()
    if isinstance(v, float) and v.is_integer():
        return int(v)
    return v


# ------------------------------------------------------------------ ingestion

@app.get("/api/status")
def status():
    from agent.keys import pool
    p = pool()
    return {"pdfs": len(list(DATASHEETS.glob("*.pdf"))), "catalog_exists": CATALOG.exists(),
            "model": p.free_model, "paid_model": p.paid_model, "free_keys": len(p.free), "paid_keys": len(p.paid)}


@app.get("/api/pdfs")
def list_pdfs():
    return [{"name": p.name, "kb": round(p.stat().st_size / 1024)} for p in sorted(DATASHEETS.glob("*.pdf"))]


@app.post("/api/pdfs")
async def upload_pdfs(files: list[UploadFile]):
    DATASHEETS.mkdir(exist_ok=True)
    saved = []
    for f in files:
        name = Path(f.filename or "").name
        if not name.lower().endswith(".pdf"):
            raise HTTPException(400, f"{name}: only PDF files are accepted")
        data = await f.read()
        if not data.startswith(b"%PDF"):
            raise HTTPException(400, f"{name}: not a PDF file")
        (DATASHEETS / name).write_bytes(data)
        saved.append(name)
    return {"saved": saved}


@app.delete("/api/pdfs/{name}")
def delete_pdf(name: str):
    _pdf_path(name).unlink()
    return {"deleted": name}


@app.get("/api/pdfs/{name}/file")
def pdf_file(name: str):
    return FileResponse(_pdf_path(name), media_type="application/pdf")


@app.get("/api/pdfs/{name}/inspect")
def inspect_pdf(name: str):
    """What the extraction step reads from one PDF, before cleaning."""
    doc = extract(_pdf_path(name))
    return {"file": doc.file, "title": doc.title, "summary": doc.summary, "pages": doc.pages,
            "tables_found": doc.tables_found, "problems": doc.problems,
            "rows": [{"group": r.group, "attribute": r.attribute, "value": r.value, "page": r.page} for r in doc.rows]}


@app.post("/api/ingest")
def ingest():
    try:
        summary = run_pipeline(DATASHEETS, CATALOG)
    except FileNotFoundError as e:
        raise HTTPException(400, str(e))
    catalog_tools._load.cache_clear()  # the agent reads the fresh catalog from now on
    return summary


@app.get("/api/catalog/sheets")
def catalog_sheets():
    if not CATALOG.exists():
        raise HTTPException(404, "No catalog yet: run ingestion first")
    return pd.ExcelFile(CATALOG).sheet_names


@app.get("/api/catalog/sheet/{sheet}")
def catalog_sheet(sheet: str):
    if not CATALOG.exists():
        raise HTTPException(404, "No catalog yet: run ingestion first")
    xl = pd.ExcelFile(CATALOG)
    if sheet not in xl.sheet_names:
        raise HTTPException(404, f"No sheet {sheet}")
    header = 0 if sheet in ("Products", "Sources") else 1  # family sheets have a spec-group band on row 1
    df = pd.read_excel(xl, sheet, header=header)
    groups = None
    if header == 1:
        band = pd.read_excel(xl, sheet, header=None, nrows=1).iloc[0].tolist()
        groups, current = [], ""
        for g in band:
            current = g if isinstance(g, str) else current
            groups.append(current)
    return {"columns": list(df.columns), "groups": groups,
            "rows": [[_jsonable(v) for v in row] for row in df.itertuples(index=False)]}


@app.get("/api/catalog/download")
def download_catalog():
    if not CATALOG.exists():
        raise HTTPException(404, "No catalog yet: run ingestion first")
    return FileResponse(CATALOG, filename="catalog.xlsx")


# ------------------------------------------------------------------ agent graph & tools

TOOL_EXAMPLES = {
    "search_products": {"query": "rugged computer for trains with cameras"},
    "get_product": {"name": "EAC-2100"},
    "list_specs": {"family": "Systems"},
    "find_products": {"family": "Systems", "filters": [
        {"column": "poe_port_count", "op": ">=", "value": 2},
        {"column": "min_operating_temp_device_c", "op": "<=", "value": -20}]},
    "compare_products": {"names": ["Jetson AGX Orin 32GB", "Jetson AGX Orin 64GB"]},
    "find_alternatives": {"name": "reComputer Industrial J2012", "only_active": True},
}


EDGE_LABELS = {
    ("agent", "tools"): "tool calls", ("tools", "agent"): "results",
    ("agent", "verify"): "final answer", ("verify", "__end__"): "grounded",
    ("verify", "agent"): "ungrounded → retry once", ("__start__", "prompt_enhancer"): "message",
    ("prompt_enhancer", "agent"): "product question", ("prompt_enhancer", "respond"): "greeting · off-topic · handoff",
    ("prompt_enhancer", "clarify"): "ambiguous",
}
NODE_INFO = {
    "prompt_enhancer": ("LLM", "Front desk: classifies the message (product, greeting, handoff, off-topic, injection, "
                                "ambiguous) and rewrites product questions to stand alone. Non-product messages "
                                "never reach the answering agent."),
    "respond": ("Python", "Fixed replies for greetings, thanks, 'talk to a human', off-topic and prompt injection."),
    "clarify": ("Python", "Ambiguous names ('the Orin'): lists the matching products from the catalog and asks "
                          "which one is meant."),
    "agent": ("LLM", "Gemini plans and writes. Decides which catalog tools to call, then writes the cited answer."),
    "tools": ("Python", "Runs the requested catalog tools over catalog.xlsx. Deterministic: no LLM."),
    "verify": ("Python", "Grounding check: every number must appear in this turn's tool results; values need citations."),
    "__start__": ("", "User question (plus this conversation's history)."),
    "__end__": ("", "Answer returned to the user."),
}


@app.get("/api/agent/graph")
def agent_graph():
    """The compiled LangGraph (nodes + edges, read from the graph itself), tools with examples, system prompt."""
    from agent.graph import SYSTEM_PROMPT, TOOLS, build_graph
    from agent.keys import pool
    g = build_graph().get_graph()
    nodes = [{"id": n, "kind": NODE_INFO.get(n, ("", ""))[0], "info": NODE_INFO.get(n, ("", ""))[1],
              "tools": [t.name for t in TOOLS] if n == "tools" else []} for n in g.nodes]
    edges = [{"source": e.source, "target": e.target, "conditional": e.conditional,
              "label": EDGE_LABELS.get((e.source, e.target), "")} for e in g.edges]
    tools = [{"name": t.name, "description": t.description, "args": t.args, "example": TOOL_EXAMPLES.get(t.name, {})}
             for t in TOOLS]
    p = pool()
    return {"nodes": nodes, "edges": edges, "mermaid": g.draw_mermaid(), "tools": tools,
            "models": {"free": p.free_model, "paid": p.paid_model}, "system_prompt": SYSTEM_PROMPT}


@app.get("/api/keys")
def key_status():
    """Key pool usage (variable names and counters only, never key values)."""
    from agent.keys import pool
    p = pool()
    return {"free_model": p.free_model, "paid_model": p.paid_model, "keys": p.status()}


@app.get("/api/eval/report")
def eval_report():
    path = ROOT / "output" / "eval" / "report.json"
    if not path.exists():
        raise HTTPException(404, "No evaluation report yet: run tests/eval_agent.py then tests/eval_report.py")
    return FileResponse(path, media_type="application/json")


class ToolCall(BaseModel):
    args: dict = {}


@app.post("/api/agent/tools/{name}")
def run_tool(name: str, call: ToolCall):
    """Run one catalog tool directly (no LLM), to see exactly what the agent receives."""
    from agent.graph import TOOLS
    tool = next((t for t in TOOLS if t.name == name), None)
    if tool is None:
        raise HTTPException(404, f"No tool {name}")
    try:
        return tool.invoke(call.args)
    except Exception as e:
        raise HTTPException(400, f"{type(e).__name__}: {e}")


# ------------------------------------------------------------------ chat

class ChatRequest(BaseModel):
    message: str
    thread_id: str = "default"


@app.post("/api/chat")
def chat(req: ChatRequest):
    if not CATALOG.exists():
        raise HTTPException(400, "No catalog yet: run ingestion first")
    from agent.graph import ask  # imported lazily so the ingestion UI works without an API key
    try:
        return ask(req.message, req.thread_id)
    except KeyError as e:
        raise HTTPException(500, f"Missing setting {e}: add it to .env")
    except Exception as e:  # surface model/API errors to the UI instead of a blank 500
        raise HTTPException(502, f"{type(e).__name__}: {e}")


app.mount("/", StaticFiles(directory=STATIC, html=True), name="static")
