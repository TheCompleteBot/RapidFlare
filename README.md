# NVIDIA Marketplace: datasheet ingestion, product catalog and demo agent

A pre-sales demo for a prospect that sells NVIDIA Jetson modules and partner edge-AI systems.

- **Ingestion pipeline:** turns 20 datasheet PDFs into one Excel catalog. Python only, **no LLM**. Every value records the datasheet and page it came from.
- **Product agent:** a LangGraph agent (Gemini) that answers from that catalog only, cites the page for every value, and says so when the datasheets don't contain the answer.
- **Web UI:** a FastAPI app to run ingestion, browse the catalog, chat with the agent, and inspect the agent graph.

| | |
|---|---|
| Demo Pack (for the Sales rep) | [`docs/demo_pack.md`](docs/demo_pack.md): use cases, 5 demo queries with recorded answers, questions, assumptions |
| Catalog | [`output/catalog.xlsx`](output/catalog.xlsx): 20 products, 530 values, every value with file + page |
| Evaluation | [`output/eval/report.md`](output/eval/report.md): 51 judged questions, retrieval benchmark, latency |
| Workflow diagram | [`docs/workflow.png`](docs/workflow.png) (source: [`docs/workflow.drawio`](docs/workflow.drawio)) |

---

## 1. How to run

**Requirements:** Python 3.11. The datasheet PDFs are not in the repo: put them in `datasheets/`.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Ingestion: PDFs -> Excel catalog, one run, no LLM (about 1 second for 20 PDFs)
python -m pipeline.run --in datasheets --out output/catalog.xlsx

# Tests: values checked against the PDFs, family detection, tools, verifier
python -m tests.test_pipeline
python -m tests.test_tools
```

**Agent and web UI** need a Gemini API key in a `.env` file:

```bash
# .env
GEMINI_API_KEY=...
GEMINI_MODELS=gemini-3.7-flash   # optional: the model used in the evaluation below

uvicorn app.main:app --port 8000      # then open http://127.0.0.1:8000
```

The UI has four tabs: **Chat**, **Ingestion & catalog** (upload PDFs, run ingestion, inspect what was extracted from a PDF, browse every sheet), **Agent graph & tools** (the compiled LangGraph, and each tool runnable without the LLM), and **Evaluation**. Interactive API docs are at `/docs`.

**Evaluation** (optional, uses the API):

```bash
python -m tests.eval_search                                   # retrieval benchmark (26 queries)
python -m tests.eval_agent --workers 2 --resume              # 51 end-to-end questions
python -m tests.eval_report                                   # metrics -> output/eval/report.md
```

The evaluation used Gemini 3.7 Flash (`GEMINI_MODELS=gemini-3.7-flash`).

### API routes

| Layer | Method | Route | Purpose |
|---|---|---|---|
| Ingestion | `GET` / `POST` / `DELETE` | `/api/pdfs`, `/api/pdfs/{name}` | list, upload, delete datasheets |
| | `GET` | `/api/pdfs/{name}/inspect` | what extraction reads from one PDF |
| | `POST` | `/api/ingest` | run the pipeline (PDFs -> Excel) |
| Catalog | `GET` | `/api/catalog/sheets`, `/api/catalog/sheet/{sheet}`, `/api/catalog/download` | browse / download the catalog |
| Agent | `POST` | `/api/chat` | `{message, thread_id}` -> answer, citations, trace, verification |
| | `GET` / `POST` | `/api/agent/graph`, `/api/agent/tools/{name}` | graph structure; run a tool directly |
| Ops | `GET` | `/api/status`, `/api/eval/report` | health, evaluation report |

---

## 2. Workflow

![End-to-end workflow](docs/workflow.png)

1. **Ingestion (offline, no LLM):** PDF -> layout-based extraction -> value parsing -> summary-line facts -> family detection -> Excel with checks.
2. **Catalog:** `catalog.xlsx` is the store. The UI reads it; the agent's tools read it (read-only).
3. **Agent (online):** every message first goes through a **prompt enhancer** that routes it. Greetings, "talk to a human", off-topic and prompt-injection messages get fixed replies; ambiguous names ("the Orin") get a clarifying question listing the real matching products. Product questions go to the **agent**, which calls deterministic **tools** over the catalog, writes a cited answer, and passes a code-only **verifier** before the answer is returned.

**Models:** Gemini 3.7 Flash for the prompt enhancer and the agent (the configuration evaluated below); `gemini-embedding-2` for the semantic part of search.

**What is stored where:**

| Store | Holds | Lives |
|---|---|---|
| `output/catalog.xlsx` | products, values, sources | disk; rebuilt by ingestion |
| `output/embeddings_cache.json` | 20 product embeddings | disk; built on first search, re-embedded only if a product's text changes |
| LangGraph `MemorySaver` | conversation history per `thread_id` | memory; lost on server restart |

---

## 3. The catalog format, and why

| Sheet | Rows | Purpose |
|---|---|---|
| **Products** | 20 | Master index: product, family, *why* it got that family, manufacturer, source PDF, ingestion check, links to its rows in the other sheets |
| **Modules / DevKits / Systems** | 12 / 3 / 5 | One row per product, one column per spec, **only the columns that family uses** (28 / 29 / 62 spec columns). Numbers are stored as numbers with the unit in the column name; ranges are split into `_min` / `_max` |
| **Sources** | 530 | One row per value: spec as printed in the PDF, value as printed, normalized value, unit, **source file, page**, and method (`pdf table`, `summary text`, `inferred from filename`) |

**Why this format**
- **It follows how product catalogs are built in practice.** Distributors and PIM systems (Digi-Key and Octopart categories, Akeneo families, ETIM classes) group products into families with their own attribute sets, on top of a store of individual values. This catalog has the same shape, so it can move to a database or a PIM later without redesign.
- **Family sheets make filtering and comparing work.** The three product types share few specs (a module has ~16, a partner system ~50; 77 distinct attributes overall). One sheet per family keeps each table dense: "fanless systems with ≥ 2 PoE ports at -20 °C" is a single filter.
- **Sources is the provenance record.** It satisfies "record the source of every value" and keeps the original text next to the cleaned value, so nothing is lost when a value is normalized.
- **Products is the entry point,** and doubles as a per-PDF ingestion report.
- **Values appear twice** (family sheet + Sources). Both are generated in the same run, so they cannot drift; each layout serves a different question (compare vs. "where does this come from").
- **Adding and removing items is easy.** Nothing in the catalog is edited by hand: it is rebuilt from the PDFs in one run (about 1 second for 20 datasheets), from the UI or `POST /api/ingest`.

  | Change | What to do | What happens in the catalog |
  |---|---|---|
  | **Add a product** | drop its datasheet into `datasheets/` (or upload it in the UI) and re-run | a new row in its family sheet, its values in Sources, an entry in Products |
  | **Remove a product** | delete its datasheet and re-run | its rows disappear from every sheet; nothing is left behind |
  | **A product brings a new spec** | nothing | a new column appears in that family's sheet only; the other families are untouched |
  | **A new kind of product** (a Device Type not seen before) | nothing | it gets its own family sheet; add one line in `pipeline/config.py` to group it with an existing family instead |
  | **A datasheet is updated** | replace the PDF and re-run | the product's values and sources are refreshed |

  At scale, re-running everything becomes the slow part; the plan in [Automating this for many companies](#automating-this-for-many-companies) re-extracts only new or changed PDFs.

**How the structure is detected, not hardcoded**
- **Columns** come from whatever attributes the tables contain; there is no attribute list in the code.
- **Values are typed by shape:** `15–60 W` -> range, `275 TOPS` -> number + unit, `Yes/No` -> boolean, everything else stays text. An attribute becomes numeric only if every product's value for it has the same shape and unit, which stops look-alikes (Cellular `5G` / `4G/LTE`, PoE `802.3af` / `802.3at`) from being misread as numbers.
- **Family detection follows a waterfall (fallback hierarchy):** use the strongest evidence available, and only fall through to the next step when it is missing.
  1. **Device Type present → take the family from it.** The datasheet states its own type (System-on-Module, Developer Kit, Board Kit). This is exact, and decides 15 of the 20 products.
  2. **No Device Type → family detection by similarity.** Compare the product's set of spec names with the products already typed in step 1 (Jaccard ≥ 0.5) and take the family of the closest match.
  3. **Still no match → default to Systems,** flagged for review if it doesn't resemble the other systems either.

  The 5 partner systems have no Device Type row and fall through to step 3: they are only 0.10–0.16 similar to any module or kit, and 0.63–0.87 similar to each other, so the split is clear. Every product's `family_reason` column records which step decided.

---

## 4. Where extraction fell short, what would break, and where an LLM would help

**What the pipeline handles well:** all 20 PDFs pass the ingestion checks (every word inside each table ends up in a cell; every extracted value lands in its family sheet), and 17 values spot-checked against the PDFs in `tests/test_pipeline.py` match.

**Where it falls short today**
- **Facts in prose are only partly captured.** The one-line summary under each title holds facts the table doesn't (the dev kit's $249 price, "up to 125 W", FP16 performance for the Nano and TX2). These are pulled out with a few regex rules; anything outside those patterns stays as plain text in Sources.
- **No attribute alias map.** Columns are named from the PDF's wording, so a second vendor writing "Operating Temperature (Max)" instead of "Max Operating Temp (device)" would get a separate column, and filters on one would miss the other. With these 20 PDFs the wording is consistent, so it doesn't show yet.
- **Some values stay text by design.** Dimensions (`155 × 159 × 57 mm`, axis order not stated), certifications and shock/vibration ratings are kept verbatim rather than guessed.
- **Family detection can't tell a dev kit from its module without the Device Type row:** a dev kit's datasheet lists its module's specs. Measured: spec-name similarity gets 16/20 in leave-one-out, text similarity 14/20, value similarity (Gower) 6/20; all misses are kit-vs-module. The product type has to come from what the document says.

**What would break if the datasheets came in a different layout**

| Layout change | Effect today |
|---|---|
| Scanned PDF (no text layer) | Nothing extracted: no OCR step |
| Borderless tables | Not detected: table detection relies on ruling lines |
| One table with a column per SKU | Read as attribute/value pairs, so the products would be mixed up |
| Merged or nested cells | Cell boundaries can be wrong |
| Title not the largest text (e.g. a big logo or banner) | Wrong product name |
| Specs in paragraphs or bullet lists instead of tables | Only the summary-line regex rules would catch anything |

The pipeline reports problems instead of hiding them: the coverage check flags a table whose text wasn't fully captured, and unknown families are flagged for review.

**Where an LLM would have helped (outside the pipeline, as suggestions a person approves)**
- **Reading prose:** turning summary lines and paragraph specs into attribute/value pairs, instead of regex rules.
- **Attribute aliases:** proposing that "Operating Temperature (Max)" is the existing `max_operating_temp_device_c`.
- **Review queue:** checking flagged items, e.g. the dev kit summary says it is compatible with Orin NX *and* Orin Nano modules while its table lists only Orin Nano.
- **Product type from text** when a datasheet has no Device Type row.

For complex layouts, non-LLM document models (OCR, table-structure recognition such as Docling) are the next step for extraction itself.

---

## 5. What I noticed reviewing the catalog, and what I would change

**Noticed**
- **The dev kit's summary and table disagree:** the summary says it works with all Orin NX / Orin Nano modules; its `Compute Module Families` row lists only Jetson Orin Nano.
- **Three products are end-of-life:** Jetson TX2, Neousys NRU-120S and Seeed reComputer J2012. The agent flags them and won't recommend them for new designs.
- **NVIDIA datasheets have no Manufacturer or Lifecycle row.** Manufacturer is filled from the file name and marked as inferred; lifecycle is left empty rather than assumed.
- **TOPS figures are not always comparable:** one datasheet says sparse INT8, another dense, most don't say. The Jetson Nano and TX2 have no TOPS value at all (only FP16 in the summary line), and the IGX Thor products give FP4 TFLOPS instead.
- **Temperature limits mean different things:** modules state TTP / junction limits, systems state ambient operating temperature. They are deliberately kept in separate columns; merging them would let a filter compare a chip limit with a room temperature.
- **The price appears once** (the dev kit's $249, in its summary line). Price, lead time and stock are otherwise absent, which is why the agent's refusals matter.

**What I would change**
- **An attribute alias registry** (`attributes.yaml`) plus a "new attributes" review list, so wording differences between vendors map to one column.
- **Directional replacement scoring.** `find_alternatives` uses Gower similarity, which is symmetric: it penalizes upgrades (more ports, wider temperature range). Replacements should be scored form-fit-function style: hard checks (input voltage and temperature ranges cover the original's, same or newer module family), "meets or exceeds" scores per spec, and A/B/C tiers.
- **Variants as parent/child rows** (AGX Orin 32GB / 64GB / Industrial share most specs).
- **A data-quality scorecard** per run: completeness of core fields per family, range checks, min ≤ max, uniqueness, and provenance coverage, with a small hand-labelled gold set for value-level precision/recall.

---

## Evaluation

Full report: [`output/eval/report.md`](output/eval/report.md). 51 questions, judged by reading every answer, plus automatic rule checks.

**Answers (Gemini 3.7 Flash)**

| Metric | Before the prompt enhancer | With prompt enhancer + verifier fixes |
|---|---|---|
| Answer accuracy (all questions) | 93.5% | **100%** (51/51) |
| Hallucination rate | 2.2% | **0%** |
| Refusal recall (TPR) / specificity (TNR) | 93.8% / 100% | **100% / 100%** |
| Over-refusal (FPR) | 0% | **0%** |
| Citation coverage (answered) | 96.2% | **100%** |
| Agent search Recall@1 / @3 | 79.2% / 91.7% | **90.5% / 95.2%** |
| Latency p50 / p95 / p99 | 13.2 / 37.5 / 40.0 s | 11.7 / 32.5 / 46.8 s |

The questions cover lookups, comparisons, filters, recommendations, multi-turn follow-ups and typos, plus questions the agent must **not** answer: price, lead time, MTBF, a product not in the catalog, off-topic requests, false premises and prompt injection. Non-product messages now return in about 3 s; product questions pay one extra LLM call for the enhancer (lookup p50 6.1 s -> 9.8 s).

**Retrieval** (26 labelled queries: names and typos, manufacturers, spec terms, descriptions)

| Method | Hit@1 | Recall@3 | MRR | nDCG@5 |
|---|---|---|---|---|
| Fuzzy name match only (first version) | 0.38 | 0.38 | 0.38 | 0.38 |
| BM25 only | 0.73 | 0.85 | 0.80 | 0.82 |
| Embeddings only | 0.81 | 0.86 | 0.87 | 0.87 |
| **Hybrid: fuzzy + BM25 + embeddings, fused with RRF** | **0.92** | **0.97** | **0.96** | **0.97** |

**Caveat:** the question set and the judging are mine. This is a solid internal evaluation, not an independent benchmark; 51 questions can't show every failure.

**Grounding checks in code** (no LLM): every number in an answer must come from that turn's tool results or be derivable from them (differences, ratios, °C/°F); lifecycle claims (Active / EOL) must match the catalog; stated values need `[file p.N]` citations. A failing answer is sent back to the agent once.

---

## Automating this for many companies

- **Per-customer configuration, not code:** family mapping (`DEVICE_TYPE_FAMILIES`), summary-line rules and the attribute alias registry live in config; each new customer adds entries, and an LLM can propose them for review.
- **Incremental ingestion:** hash each PDF and re-extract only new or changed files; keep facts in a database (products, attributes, aliases, values with provenance) and generate Excel as an export.
- **A review queue** for anything uncertain: unknown attributes, products that matched no family, summary-vs-table conflicts, failed coverage checks.
- **A per-customer question set**, run on every change, with the same metrics as above (accuracy, refusals, hallucination, retrieval recall, latency).

## Scaling

### Prompt enhancer: product names in the prompt
The prompt enhancer receives every product **name** from the Products sheet, so it can tell a real product ("the EAC-2100") from something that isn't in the catalog ("Raspberry Pi 5", "the weather").

- **Today:** 20 products, so the full name list is about 200 words and fits easily in the prompt.
- **At scale:** with thousands of products the full list would not fit in the prompt.
- **Scalable version:** run the hybrid search on the user's message first, and give the enhancer only the **top ~20 matching product names**. Same routing logic, just pre-filtered.

### Other parts
- **Search:** with 20 products, search compares the query embedding against all 20 vectors directly. At thousands of products this moves to a vector index (FAISS, pgvector, Qdrant).
- **Conversation memory** is in-process: lost on restart and not shared between server workers. Production would use a persistent checkpointer (SQLite / Postgres) and trim or summarize long histories.

---

## Repository layout

```
pipeline/   ingestion: extract.py, parse.py, catalog.py, excel.py, config.py, run.py
agent/      graph.py (LangGraph), catalog_tools.py, hybrid_search.py, keys.py
app/        FastAPI backend + web UI (static/index.html)
tests/      test_pipeline.py, test_tools.py, eval_search.py, eval_agent.py, eval_report.py
output/     catalog.xlsx, eval/ (report, judgments, retrieval results)
docs/       workflow diagram (.drawio + .png)
scripts/    inspect_pdf.py: print what pdfplumber extracts from one PDF
```
