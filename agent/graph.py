"""LangGraph agent: Gemini plans and writes; deterministic tools retrieve; a code check verifies.

    START -> agent --(tool calls)--> tools --> agent ... --(final answer)--> verify --> END
                                                                     \--(ungrounded, 1 retry)--> agent
"""
import json
import os
import re
from typing import Literal, Optional, Union

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from pydantic import BaseModel, Field

from . import catalog_tools as ct
from .keys import call_with_pool, pool

load_dotenv()
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")  # paid-key model; free keys use keys.pool().free_model
MAX_VERIFY_RETRIES = 1

SYSTEM_PROMPT = """You are Rapidflare's product agent for NVIDIA Marketplace, which sells NVIDIA Jetson \
modules, developer kits and partner edge-AI systems built on them. You help customers on the website \
and the Sales team pick the right product.

Rules:
- Answer ONLY from catalog tool results. Never use outside knowledge for specs, prices or availability.
- Always call tools before answering a product question. Use list_specs to learn valid column names \
before calling find_products.
- Use search_products to find candidates from names, manufacturers, spec terms or use-case wording; it \
ranks by relevance, so verify a candidate with get_product before recommending it. Use find_products for \
numeric or exact requirements (counts, temperatures, voltages, lifecycle). Combine them for questions \
that mix both.
- Cite every spec value you state with its source in square brackets, exactly as the tool returns it, \
e.g. "65 °C [Vecow_EAC_2100_datasheet.pdf p.1]". Use plain square brackets only: never markdown links \
or tool names inside citations.
- If the catalog does not contain the answer (e.g. price, lead time, stock), say clearly that it is not \
in the datasheets and suggest contacting Sales. Do not guess.
- When find_products lists products under 'unknown_not_stated_in_datasheet', mention them as \
"not stated in the datasheet" instead of including or excluding them.
- Flag products whose lifecycle status is EOL and do not recommend them for new designs.
- Product families: Modules (system-on-modules), DevKits (developer/board kits), Systems (partner \
edge-AI computers). A system "can host" the modules in its Compute Module Families.
- Be concise and structured: short intro, then bullets or a small table. Write for an engineer."""


class Filter(BaseModel):
    column: str = Field(description="Spec column name, exactly as returned by list_specs")
    op: Literal["==", "!=", ">=", "<=", ">", "<", "contains"]
    value: Union[float, str, bool] = Field(description="Number, text, or true/false")


@tool
def search_products(query: str) -> dict:
    """Find products from free text: a (misspelled or partial) product name, a manufacturer or product line,
    a spec term (e.g. 'EN50155', 'GMSL', 'IP67', 'JetPack 6.2') or a use-case description (e.g. 'computer
    for trains', 'waterproof outdoor box'). Hybrid retrieval: fuzzy name matching + BM25 keywords + semantic
    embeddings, fused by rank. Returns ranked candidates with why each matched. Not for numeric limits
    (use find_products for 'at least 2 PoE ports', '-20 °C')."""
    from .hybrid_search import hybrid_search
    return hybrid_search(query)


@tool
def get_product(name: str) -> dict:
    """All specs of one product with value as printed in the PDF, normalized value, unit and source (file + page)."""
    return ct.get_product(name)


@tool
def list_specs(family: Optional[str] = None) -> dict:
    """Spec columns available per family (Modules, DevKits, Systems) with type, unit and example values."""
    return ct.list_specs(family or "")


@tool
def find_products(filters: list[Filter], family: Optional[str] = None) -> dict:
    """Exact filtering of products by spec values, e.g. poe_port_count >= 2. family: Modules, DevKits,
    Systems, or omit for all. Products that don't state a filtered spec are returned separately as unknown."""
    return ct.find_products([f.model_dump() for f in filters], family or "")


@tool
def compare_products(names: list[str]) -> dict:
    """Side-by-side comparison of 2-4 products, with differing specs listed first and sources for every value."""
    return ct.compare_products(names)


@tool
def find_alternatives(name: str, only_active: bool = False) -> dict:
    """Products in the same family most similar in capability to the given one (Gower similarity over shared
    specs). Use for 'what can replace X' or 'something like X'. only_active excludes EOL products."""
    return ct.find_alternatives(name, only_active=only_active)


TOOLS = [search_products, get_product, list_specs, find_products, compare_products, find_alternatives]


class State(MessagesState):
    verify_retries: int
    verification: dict


_llms = {}


def _llm_for(key, model):
    """One chat model per key (retries off: the key pool rotates keys on 429 instead)."""
    if (key.name, model) not in _llms:
        _llms[(key.name, model)] = ChatGoogleGenerativeAI(model=model, google_api_key=key.value, max_retries=0,
                                                          timeout=90).bind_tools(TOOLS)
    return _llms[(key.name, model)]


def _text(content):
    if isinstance(content, str):
        return content
    return "".join(part.get("text", "") if isinstance(part, dict) else str(part) for part in content)


# ---------------------------------------------------------------- nodes

def agent_node(state: State):
    messages = [SystemMessage(SYSTEM_PROMPT)] + state["messages"]

    def call(key, model):
        response = _llm_for(key, model).invoke(messages)
        response.response_metadata["key_used"] = f"{key.name} ({key.tier}, {model})"
        return response

    return {"messages": [call_with_pool(call)]}


NUMBER_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def _numbers(text):
    return {n.replace(",", "").rstrip(".").lstrip("-") for n in NUMBER_RE.findall(text)}


def verify_node(state: State):
    """Grounding check in code: every number in the answer must come from this turn's tool results
    (or the question), and an answer that states values must carry citations."""
    messages = state["messages"]
    last_human = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage) and m.name != "verifier")
    turn = messages[last_human:]
    answer = _text(turn[-1].content)
    evidence = " ".join(_text(m.content) for m in turn if isinstance(m, ToolMessage))
    question = _text(messages[last_human].content)

    # numbers inside citations and product names are identifiers, not claims
    claims = re.sub(r"\[[^\]]*\]", " ", answer)
    for name in ct._load()[0].product_name:
        claims = claims.replace(name, " ")
    stated = {n for n in _numbers(claims) if n not in ("0", "1")}
    unsupported = sorted(stated - _numbers(evidence) - _numbers(question))
    used_tools = any(isinstance(m, ToolMessage) for m in turn)
    has_citation = bool(re.search(r"\[[^\]]*\.pdf[^\]]*\]", answer))

    problems = []
    if unsupported:
        problems.append(f"numbers not found in any tool result: {unsupported}")
    if stated and used_tools and not has_citation:
        problems.append("spec values are stated without [file p.N] citations")
    retries = state.get("verify_retries", 0)
    verdict = {"passed": not problems, "problems": problems, "numbers_checked": len(stated), "retries": retries}

    if problems and retries < MAX_VERIFY_RETRIES:
        feedback = HumanMessage(name="verifier", content=(
            "Verifier: your answer failed the grounding check: " + "; ".join(problems) +
            ". Use only values from tool results, cite each one, and rewrite the answer."))
        return {"messages": [feedback], "verify_retries": retries + 1, "verification": verdict}
    return {"verification": verdict, "verify_retries": 0}


def route_after_agent(state: State):
    return "tools" if getattr(state["messages"][-1], "tool_calls", None) else "verify"


def route_after_verify(state: State):
    return "agent" if isinstance(state["messages"][-1], HumanMessage) else END


def build_graph():
    g = StateGraph(State)
    g.add_node("agent", agent_node)
    g.add_node("tools", ToolNode(TOOLS))
    g.add_node("verify", verify_node)
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", route_after_agent, {"tools": "tools", "verify": "verify"})
    g.add_edge("tools", "agent")
    g.add_conditional_edges("verify", route_after_verify, {"agent": "agent", END: END})
    return g.compile(checkpointer=MemorySaver())


GRAPH = None


def ask(question: str, thread_id: str = "default") -> dict:
    """Run one turn. Returns the answer plus a trace of tool calls and the verification result."""
    global GRAPH
    if GRAPH is None:
        GRAPH = build_graph()
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 25}
    before = len(GRAPH.get_state(config).values.get("messages", [])) if GRAPH.get_state(config).values else 0
    result = GRAPH.invoke({"messages": [HumanMessage(question)], "verify_retries": 0}, config)
    new = result["messages"][before:]

    trace, pending = [], {}
    for m in new:
        if isinstance(m, AIMessage) and m.tool_calls:
            for tc in m.tool_calls:
                pending[tc["id"]] = {"step": "tool", "tool": tc["name"], "args": tc["args"]}
                trace.append(pending[tc["id"]])
        elif isinstance(m, ToolMessage) and m.tool_call_id in pending:
            content = _text(m.content)
            try:
                content = json.loads(content)
            except (json.JSONDecodeError, TypeError):
                pass
            pending[m.tool_call_id]["result"] = content
        elif isinstance(m, HumanMessage) and m.name == "verifier":
            trace.append({"step": "verifier_feedback", "message": _text(m.content)})
    answer = next(_text(m.content) for m in reversed(new) if isinstance(m, AIMessage) and not m.tool_calls)
    keys_used = [m.response_metadata.get("key_used") for m in new
                 if isinstance(m, AIMessage) and m.response_metadata.get("key_used")]
    return {"answer": answer, "trace": trace, "verification": result.get("verification", {}),
            "model": pool().free_model, "llm_calls": len(keys_used), "keys_used": keys_used}
