"""Hybrid product retrieval: fuzzy name matching + BM25 keywords + Gemini embeddings, fused by RRF.

Each signal ranks the 20 products on its own; Reciprocal Rank Fusion then merges the rankings:
    rrf(product) = sum over signals of 1 / (k + rank_in_that_signal)
so a product ranked well by several signals rises, and no score scales need to be tuned.

    fuzzy      characters of the query vs the product's identity (name, manufacturer, product line):
               tolerant of typos and partial names ("recomputr j2012", "EAC2100")
    bm25       whole words anywhere in the product's text (summary + every "spec: value"),
               rare words weigh more ("EN50155", "GMSL")
    embedding  meaning ("trains" ~ "railway", "waterproof" ~ "IP67"), via Gemini embeddings

Numeric constraints ("2+ PoE ports", "-20 °C") are NOT handled here: embeddings are poor at numbers.
Those belong to find_products' exact filters.
"""
import difflib
import hashlib
import json
import math
import os
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import catalog_tools as ct

EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-2")
CACHE = Path(__file__).resolve().parent.parent / "output" / "embeddings_cache.json"
RRF_K = 60
PER_SIGNAL_DEPTH = 10  # each signal contributes its top-N to the fusion
FUZZY_MIN = 0.75       # fuzzy votes only above this (see hybrid_search)


# Standard English stop words: without this, BM25 ranks products whose text happens to contain
# "for" or "with" (e.g. "for physical AI") for any query that uses those words.
STOP_WORDS = set("""a an and are as at be by for from has have in into is it its of on or that the
their this to was were which with what who can i me my need we want our something""".split())


def tokens(text):
    return re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", str(text).lower())


def content_tokens(text):
    return [t for t in tokens(text) if t not in STOP_WORDS]


# ---------------------------------------------------------------- product documents

def product_documents():
    """One text per product: identity line, summary line, then every spec as 'spec: value'
    (compact key-value text embeds best for structured specs)."""
    products, sources, _ = ct._load()
    docs = {}
    for _, p in products.iterrows():
        rows = sources[sources.product_id == p.product_id]
        identity = [p.product_name, p.manufacturer, p.family]
        identity += list(rows.loc[rows.spec_group == "Identity", "value_in_pdf"].dropna().astype(str))
        summary = " ".join(rows.loc[rows.catalog_column == "summary", "value_in_pdf"].dropna().astype(str))
        specs = [f"{s}: {v}" for s, v, c in zip(rows.spec_in_pdf, rows.value_in_pdf, rows.catalog_column)
                 if c != "summary" and isinstance(v, str) and v]
        docs[p.product_id] = {
            "name": p.product_name,
            "identity": " ".join(dict.fromkeys(str(x) for x in identity if x)),
            "text": "\n".join([f"{p.product_name} ({p.manufacturer}, {p.family})", summary] + specs),
        }
    return docs


# ---------------------------------------------------------------- signal 1: fuzzy

def fuzzy_scores(query, docs):
    """max of: whole-query vs name similarity, and the average best per-word similarity against
    the identity words (so each query word may be misspelled or in any order)."""
    q = query.lower().strip()
    q_words = tokens(q)
    out = {}
    for pid, d in docs.items():
        whole = difflib.SequenceMatcher(None, q, d["name"].lower()).ratio()
        id_words = tokens(d["identity"])
        per_word = [max((difflib.SequenceMatcher(None, w, x).ratio() for x in id_words), default=0) for w in q_words]
        words = sum(per_word) / len(per_word) if per_word else 0
        out[pid] = max(whole, words)
    return out


# ---------------------------------------------------------------- signal 2: BM25

class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.toks = {pid: content_tokens(d["text"]) for pid, d in docs.items()}
        self.n = len(self.toks)
        self.avg = sum(map(len, self.toks.values())) / max(self.n, 1)
        self.df = Counter(w for t in self.toks.values() for w in set(t))
        self.k1, self.b = k1, b

    def idf(self, w):
        return math.log(1 + (self.n - self.df[w] + 0.5) / (self.df[w] + 0.5))

    def scores(self, query):
        out, matched = {}, {}
        q = content_tokens(query)
        for pid, t in self.toks.items():
            tf = Counter(t)
            s, hit = 0.0, []
            for w in q:
                if tf[w]:
                    s += self.idf(w) * tf[w] * (self.k1 + 1) / (tf[w] + self.k1 * (1 - self.b + self.b * len(t) / self.avg))
                    hit.append(w)
            out[pid], matched[pid] = s, hit
        return out, matched


# ---------------------------------------------------------------- signal 3: embeddings

def _embed(texts, task):
    """One request per text: gemini-embedding-2 treats a list of contents as ONE multimodal input
    and returns a single vector, so batching would silently merge products. Each request goes
    through the key pool (free keys first, rotate on 429, paid keys as fallback)."""
    from google.genai import types
    from .keys import call_with_pool, genai_client
    config = types.EmbedContentConfig(task_type=task)
    vecs = np.array([call_with_pool(lambda key, model: genai_client(key).models.embed_content(
        model=model, contents=t, config=config), models=EMBED_MODEL).embeddings[0].values for t in texts], dtype=float)
    return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)


def document_embeddings(docs):
    """Embed each product text once; cached on disk, keyed by model + text hash,
    so only new or changed products are re-embedded after an ingestion run."""
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    keys = {pid: hashlib.sha256(f"{EMBED_MODEL}\n{d['text']}".encode()).hexdigest() for pid, d in docs.items()}
    missing = [pid for pid in docs if keys[pid] not in cache]
    if missing:
        vecs = _embed([docs[pid]["text"] for pid in missing], "RETRIEVAL_DOCUMENT")
        for pid, v in zip(missing, vecs):
            cache[keys[pid]] = v.tolist()
        CACHE.parent.mkdir(exist_ok=True)
        CACHE.write_text(json.dumps(cache))
    return {pid: np.array(cache[keys[pid]]) for pid in docs}


@lru_cache(maxsize=512)
def _query_vector(query):
    return _embed([query], "RETRIEVAL_QUERY")[0]


def embedding_scores(query, docs):
    doc_vecs = document_embeddings(docs)
    q = _query_vector(query)
    return {pid: float(v @ q) for pid, v in doc_vecs.items()}


# ---------------------------------------------------------------- fusion

def rank(scores, min_score=0.0, depth=PER_SIGNAL_DEPTH):
    ordered = sorted((pid for pid, s in scores.items() if s > min_score), key=lambda p: -scores[p])
    return {pid: i + 1 for i, pid in enumerate(ordered[:depth])}


def hybrid_search(query, top_n=5, signals=("fuzzy", "bm25", "embedding"), k=RRF_K):
    """Returns the top products with each signal's rank and score, and the keywords BM25 matched."""
    docs = product_documents()
    scores, ranks, matched = {}, {}, {}
    if "fuzzy" in signals:
        scores["fuzzy"] = fuzzy_scores(query, docs)
        # Fuzzy is a NAME matcher: it only votes when the query looks like a name, i.e. on average each
        # query word closely matches an identity word. At a lower bar, descriptive queries leak in
        # ("computer for trains" -> "reComputer", "industrial" -> "AGX Orin Industrial").
        ranks["fuzzy"] = rank(scores["fuzzy"], min_score=FUZZY_MIN)
    if "bm25" in signals:
        scores["bm25"], matched = BM25(docs).scores(query)
        ranks["bm25"] = rank(scores["bm25"])
    unavailable = []
    if "embedding" in signals:
        try:
            scores["embedding"] = embedding_scores(query, docs)
            ranks["embedding"] = rank(scores["embedding"])
        except Exception as e:  # API down / no key: degrade to fuzzy + BM25 instead of failing the search
            unavailable.append(f"embedding ({type(e).__name__})")

    fused = {pid: sum(1 / (k + r[pid]) for r in ranks.values() if pid in r) for pid in docs}
    ordered = sorted((p for p in fused if fused[p] > 0), key=lambda p: -fused[p])[:top_n]
    products = ct._load()[0].set_index("product_id")
    return {"query": query, "method": "hybrid: fuzzy name + BM25 keywords + embeddings, fused by RRF",
            "signals_unavailable": unavailable, "matches": [{
        "product_id": pid, "product_name": docs[pid]["name"], "family": products.loc[pid, "family"],
        "manufacturer": products.loc[pid, "manufacturer"], "rrf_score": round(fused[pid], 4),
        "signals": {s: {"rank": ranks[s].get(pid), "score": round(scores[s][pid], 3)} for s in ranks},
        "keywords_matched": matched.get(pid, []),
    } for pid in ordered]}
