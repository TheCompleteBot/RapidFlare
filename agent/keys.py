"""Gemini API key pool: load is spread over (key, model) SLOTS, free tier first, paid as fallback.

Why slots: Google rate-limits per key AND per model (measured: one paid key returned an instant 429 on
gemini-3.8-flash while gemini-3.7-flash on the same key answered). So each (key, model) pair is its own
quota bucket, and allowing a short list of models per tier multiplies the capacity.

Keys come from .env: any variable whose NAME contains "key" and whose value is a 30+ character token.
PAID if the name contains "PAID", otherwise FREE. Duplicate values are ignored.

Models per tier (in preference order), configurable in .env:
    GEMINI_FREE_MODELS  default "gemini-3.5-flash-lite,gemini-3.1-flash-lite"
                        (measured: on the free tier, Flash answers in 5-60 s or 504s; Flash-Lite in 1-4 s)
    GEMINI_PAID_MODELS  default "gemini-3.8-flash,gemini-3.7-flash,gemini-3.5-flash"

Rate limiting is proactive: each slot keeps the timestamps of its requests in the last 60 s and is skipped
once it reaches its budget (GEMINI_FREE_RPM, default 12; GEMINI_PAID_RPM, default 60). A 429 still rests
the slot for a full 65 s, longer than the limit window, because failed attempts count toward the limit and
short pauses kept every slot pinned (observed). Transient 5xx / timeouts rest the slot for 15 s.
"""
import os
import re
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import dotenv_values

ENV = Path(__file__).resolve().parent.parent / ".env"
KEY_RE = re.compile(r"^[0-9A-Za-z_.\-]{30,}$")
WINDOW_S = 60.0


@dataclass
class Key:
    name: str
    value: str = field(repr=False)
    tier: str  # "free" | "paid"


@dataclass
class Slot:
    key: Key
    model: str
    rpm: int
    sent: deque = field(default_factory=deque)  # request timestamps in the last WINDOW_S
    resting_until: float = 0.0
    calls: int = 0
    ok: int = 0
    rate_limited: int = 0
    errors: int = 0
    last_error: str = ""

    def available(self, now):
        while self.sent and now - self.sent[0] > WINDOW_S:
            self.sent.popleft()
        return now >= self.resting_until and len(self.sent) < self.rpm

    def next_free_at(self, now):
        t = self.resting_until
        if len(self.sent) >= self.rpm:
            t = max(t, self.sent[0] + WINDOW_S)
        return max(t, now)


class KeyPool:
    def __init__(self):
        env = {**dotenv_values(ENV), **{k: v for k, v in os.environ.items() if k.startswith("GEMINI")}}
        seen, keys = set(), []
        for name, value in env.items():
            value = (value or "").strip().strip('"').strip("'")
            if "KEY" in name.upper() and KEY_RE.match(value) and value not in seen:
                seen.add(value)
                keys.append(Key(name, value, "paid" if "PAID" in name.upper() else "free"))
        if not keys:
            raise RuntimeError("No Gemini API keys found in .env")
        split = lambda s: [m.strip() for m in s.split(",") if m.strip()]
        self.models = {
            "free": split(env.get("GEMINI_FREE_MODELS") or "gemini-3.5-flash-lite,gemini-3.1-flash-lite"),
            "paid": split(env.get("GEMINI_PAID_MODELS") or "gemini-3.8-flash,gemini-3.7-flash,gemini-3.5-flash"),
        }
        if env.get("GEMINI_MODELS"):  # one setting for every key (overrides the per-tier lists)
            self.models = {tier: split(env["GEMINI_MODELS"]) for tier in self.models}
        rpm = {"free": int(env.get("GEMINI_FREE_RPM") or 12), "paid": int(env.get("GEMINI_PAID_RPM") or 60)}
        self.keys = keys
        # slot order = preference: by tier, then by model preference, then keys round-robin
        self.slots = {tier: [Slot(k, m, rpm[tier]) for m in self.models[tier] for k in keys if k.tier == tier]
                      for tier in ("free", "paid")}
        self.enabled_tiers = ["free", "paid"]
        self._rr = {"free": 0, "paid": 0}
        self._lock = threading.Lock()

    # compatibility helpers used by the UI / reports
    @property
    def free(self):
        return [k for k in self.keys if k.tier == "free" and "free" in self.enabled_tiers]

    @property
    def paid(self):
        return [k for k in self.keys if k.tier == "paid" and "paid" in self.enabled_tiers]

    @property
    def free_model(self):
        return self.models["free"][0]

    @property
    def paid_model(self):
        return self.models["paid"][0]

    def acquire(self):
        """Reserve the best available slot (records the request time). None if every slot is busy."""
        now = time.time()
        with self._lock:
            for tier in self.enabled_tiers:
                slots = self.slots[tier]
                if not slots:
                    continue
                # keep model preference, rotate keys within the same model
                per_model = {}
                for s in slots:
                    per_model.setdefault(s.model, []).append(s)
                for model in self.models[tier]:
                    group = per_model.get(model, [])
                    if not group:
                        continue
                    start = self._rr[tier] % len(group)
                    for s in group[start:] + group[:start]:
                        if s.available(now):
                            self._rr[tier] += 1
                            s.sent.append(now)
                            s.calls += 1
                            return s
            return None

    def wait_time(self):
        now = time.time()
        with self._lock:
            pending = [s.next_free_at(now) for t in self.enabled_tiers for s in self.slots[t]]
        return max(0.5, min(pending) - now) if pending else 1.0

    def status(self):
        now = time.time()
        return [{"name": s.key.name, "tier": s.key.tier, "model": s.model, "calls": s.calls, "ok": s.ok,
                 "rate_limited": s.rate_limited, "errors": s.errors, "last_error": s.last_error,
                 "used_last_minute": len(s.sent), "rpm_budget": s.rpm,
                 "resting_s": max(0, round(s.resting_until - now))}
                for t in ("free", "paid") for s in self.slots[t]]


def is_rate_limit(error):
    text = f"{type(error).__name__} {error}"
    return "429" in text or "RESOURCE_EXHAUSTED" in text or "quota" in text.lower() or ("rate" in text.lower() and "limit" in text.lower())


def is_server_error(error):
    """Transient: 5xx, deadline / timeout, unavailable. Worth retrying on another slot."""
    text = f"{type(error).__name__} {error}"
    return any(s in text for s in ("500", "502", "503", "504", "DEADLINE_EXCEEDED", "UNAVAILABLE", "ServerError",
                                   "Timeout", "timed out", "INTERNAL"))


_clients = {}


def genai_client(key):
    """google-genai client for one key with the SDK's own retries OFF (its internal backoff on 429 can stall
    one key for minutes); the pool switches slots instead."""
    if key.name not in _clients:
        from google import genai
        from google.genai import types
        _clients[key.name] = genai.Client(api_key=key.value, http_options=types.HttpOptions(
            retry_options=types.HttpRetryOptions(attempts=1), timeout=60_000))
    return _clients[key.name]


POOL = None


def pool():
    global POOL
    if POOL is None:
        POOL = KeyPool()
    return POOL


def call_with_pool(fn, models=None, max_wait_s=300):
    """fn(key, model) -> result. Uses the best free slot, then paid; rests slots on 429 / 5xx and moves on.
    `models` optionally overrides the model (e.g. the embedding model): then slots are per key only for that
    model and the model list of the tier is ignored. Waits for a slot to free up, up to max_wait_s."""
    p = pool()
    deadline = time.time() + max_wait_s
    last = None
    while time.time() < deadline:
        slot = p.acquire() if models is None else _acquire_fixed_model(p, models)
        if slot is None:
            time.sleep(min(p.wait_time(), 5.0))
            continue
        model = models or slot.model
        try:
            result = fn(slot.key, model)
            slot.ok += 1
            return result
        except Exception as e:  # noqa: BLE001 - classify, then rotate or re-raise
            last = e
            slot.last_error = f"{model}: {str(e)[:200]}"
            if is_rate_limit(e):
                slot.rate_limited += 1
                slot.resting_until = time.time() + 65.0
                continue
            if is_server_error(e):
                slot.errors += 1
                slot.resting_until = time.time() + 15.0
                continue
            slot.errors += 1
            raise
    raise RuntimeError(f"No Gemini slot available within {max_wait_s}s; last error: {last}")


_fixed_slots = {}


def _acquire_fixed_model(p, model):
    """Slots for a model outside the chat lists (embeddings): one per key, same budget/rest rules."""
    now = time.time()
    with p._lock:
        for tier in p.enabled_tiers:
            for k in [k for k in p.keys if k.tier == tier]:
                s = _fixed_slots.setdefault((k.name, model), Slot(k, model, 120 if tier == "free" else 300))
                if s.available(now):
                    s.sent.append(now)
                    s.calls += 1
                    return s
    return None
