"""Thin LLM layer: structured-output calls and embeddings, with a disk cache.

All model access goes through `LLM.parse()` and `LLM.embed()`. That gives us:
  * one place to enforce structured output (Pydantic schemas),
  * a SQLite cache so re-runs (demo, evaluation) are fast, cheap and reproducible,
  * token/latency accounting for the report,
  * an easy swap to a fake model for offline tests.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TypeVar

import numpy as np
from pydantic import BaseModel

from .config import settings

T = TypeVar("T", bound=BaseModel)


class Cache:
    """Tiny key-value cache on SQLite (thread-safe enough for Streamlit)."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.execute("CREATE TABLE IF NOT EXISTS kv (k TEXT PRIMARY KEY, v TEXT)")
        self._lock = threading.Lock()

    @staticmethod
    def key(*parts: str) -> str:
        return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()

    def get(self, k: str) -> str | None:
        with self._lock:
            row = self._conn.execute("SELECT v FROM kv WHERE k = ?", (k,)).fetchone()
        return row[0] if row else None

    def set(self, k: str, v: str) -> None:
        with self._lock:
            self._conn.execute("INSERT OR REPLACE INTO kv VALUES (?, ?)", (k, v))
            self._conn.commit()


@dataclass
class Usage:
    calls: int = 0
    cached_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    embed_texts: int = 0
    seconds: float = 0.0
    by_task: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items()}


class LLM:
    """Interface implemented by OpenAILLM and FakeLLM."""

    usage: Usage

    def parse(self, system: str, user: str, schema: type[T], *, model: str | None = None, task: str = "") -> T:
        raise NotImplementedError

    def embed(self, texts: list[str]) -> np.ndarray:
        raise NotImplementedError


class OpenAILLM(LLM):
    def __init__(self, cache: Cache | None = None):
        from openai import OpenAI  # imported lazily so tests never need a key

        self.client = OpenAI()  # reads OPENAI_API_KEY from the environment
        self.cache = cache or Cache(settings.cache_path)
        self.usage = Usage()
        self._temperature_ok: dict[str, bool] = {}

    # ---------------------------------------------------------------- structured output
    def parse(self, system: str, user: str, schema: type[T], *, model: str | None = None, task: str = "") -> T:
        model = model or settings.mini_model
        k = Cache.key("parse", model, schema.__name__, json.dumps(schema.model_json_schema()), system, user)
        if (hit := self.cache.get(k)) is not None:
            self.usage.cached_calls += 1
            return schema.model_validate_json(hit)

        start = time.perf_counter()
        completion = self._create(model, system, user, schema)
        self.usage.seconds += time.perf_counter() - start
        self.usage.calls += 1
        self.usage.by_task[task or schema.__name__] = self.usage.by_task.get(task or schema.__name__, 0) + 1
        if completion.usage:
            self.usage.input_tokens += completion.usage.prompt_tokens
            self.usage.output_tokens += completion.usage.completion_tokens

        message = completion.choices[0].message
        if message.parsed is None:  # refusal or empty output
            raise RuntimeError(f"Model returned no structured output for {schema.__name__}: {message.refusal!r}")
        self.cache.set(k, message.parsed.model_dump_json())
        return message.parsed

    def _create(self, model: str, system: str, user: str, schema: type[BaseModel]):
        kwargs = dict(
            model=model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            response_format=schema,
        )
        if self._temperature_ok.get(model, True):
            try:
                return self.client.chat.completions.parse(**kwargs, temperature=0)
            except Exception as exc:  # some reasoning models reject temperature
                if "temperature" not in str(exc).lower():
                    raise
                self._temperature_ok[model] = False
        return self.client.chat.completions.parse(**kwargs)

    # ---------------------------------------------------------------- embeddings
    def embed(self, texts: list[str]) -> np.ndarray:
        out: list[list[float] | None] = []
        missing: list[int] = []
        keys = [Cache.key("embed", settings.embed_model, t) for t in texts]
        for i, k in enumerate(keys):
            hit = self.cache.get(k)
            out.append(json.loads(hit) if hit else None)
            if hit is None:
                missing.append(i)

        for start in range(0, len(missing), 256):  # API batch limit headroom
            batch = missing[start : start + 256]
            resp = self.client.embeddings.create(model=settings.embed_model, input=[texts[i] or " " for i in batch])
            self.usage.embed_texts += len(batch)
            for i, item in zip(batch, resp.data, strict=True):
                out[i] = item.embedding
                self.cache.set(keys[i], json.dumps(item.embedding))
        return _normalize(np.array(out, dtype=np.float32))


def _normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.clip(norms, 1e-9, None)


_llm: LLM | None = None


def get_llm() -> LLM:
    """Process-wide LLM instance (fake in offline mode)."""
    global _llm
    if _llm is None:
        if settings.offline:
            from .fake import FakeLLM

            _llm = FakeLLM()
        else:
            _llm = OpenAILLM()
    return _llm


def set_llm(llm: LLM) -> None:
    """Inject a specific implementation (used by tests)."""
    global _llm
    _llm = llm
