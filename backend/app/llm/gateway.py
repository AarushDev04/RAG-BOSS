import hashlib
import json
import logging
import os
import sqlite3
import time
from collections.abc import Callable
from contextlib import closing
from pathlib import Path

import httpx
from pydantic import BaseModel

from app.llm.config import BACKEND, GatewayConfig, ModelConfig, load_config

logger = logging.getLogger(__name__)


class GatewayError(RuntimeError):
    pass


class QuotaExceeded(GatewayError):
    pass


class Result(BaseModel):
    model: str
    provider: str
    text: str | None = None
    vector: list[float] | None = None
    tokens: int = 0
    cached: bool = False


class Store:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        with closing(self.connect()) as db, db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, result TEXT NOT NULL)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS calls "
                "(id INTEGER PRIMARY KEY, model TEXT NOT NULL, at REAL NOT NULL, "
                "tokens INTEGER, units INTEGER NOT NULL DEFAULT 1)"
            )
            if "units" not in {row[1] for row in db.execute("PRAGMA table_info(calls)")}:
                db.execute("ALTER TABLE calls ADD COLUMN units INTEGER NOT NULL DEFAULT 1")
            db.execute("CREATE INDEX IF NOT EXISTS calls_model_at ON calls(model, at)")

    def connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=30)

    def get(self, key: str) -> Result | None:
        with closing(self.connect()) as db:
            row = db.execute("SELECT result FROM cache WHERE key = ?", (key,)).fetchone()
        if row:
            result = Result.model_validate_json(row[0])
            result.cached = True
            return result
        return None

    def put(self, key: str, result: Result) -> None:
        with closing(self.connect()) as db, db:
            db.execute("INSERT OR REPLACE INTO cache VALUES (?, ?)", (key, result.model_dump_json()))

    def reserve(
        self, spec: ModelConfig, now: float, tokens: int, units: int = 1
    ) -> tuple[int | None, float]:
        if units > spec.rpm or units > spec.rpd:
            raise QuotaExceeded("Batch exceeds configured request limit")
        if tokens > spec.tpm or (spec.tpd is not None and tokens > spec.tpd):
            raise QuotaExceeded("Request exceeds configured token limit")
        model = f"{spec.provider}:{spec.model}"
        # A rolling 24-hour window is conservative across provider reset time zones.
        day = now - 86400
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            count, total = db.execute(
                "SELECT COALESCE(SUM(units), 0), COALESCE(SUM(tokens), 0) "
                "FROM calls WHERE model=? AND at>=?",
                (model, day),
            ).fetchone()
            if count + units > spec.rpd or (spec.tpd is not None and total + tokens > spec.tpd):
                raise QuotaExceeded("Configured daily quota exhausted")
            recent = db.execute(
                "SELECT at, tokens, units FROM calls WHERE model=? AND at>? ORDER BY at",
                (model, now - 60),
            ).fetchall()
            if (sum(row[2] for row in recent) + units > spec.rpm
                    or sum(row[1] for row in recent) + tokens > spec.tpm):
                return None, max(0.001, recent[0][0] + 60 - now)
            cursor = db.execute(
                "INSERT INTO calls(model, at, tokens, units) VALUES (?, ?, ?, ?)",
                (model, now, tokens, units),
            )
            return cursor.lastrowid, 0

    def reconcile(self, call_id: int, tokens: int) -> None:
        with closing(self.connect()) as db, db:
            db.execute("UPDATE calls SET tokens = MAX(tokens, ?) WHERE id=?", (tokens, call_id))


class Gateway:
    def __init__(
        self,
        config: GatewayConfig,
        cache_path: Path,
        *,
        client: httpx.Client | None = None,
        credentials: dict[str, str] | None = None,
        clock: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep,
        retries: int | None = None,
    ):
        self.config = config
        self.store = Store(cache_path)
        self.client = client or httpx.Client(timeout=config.settings.timeout_seconds)
        self.credentials = credentials if credentials is not None else {
            "gemini": os.getenv("GEMINI_API_KEY", ""),
            "groq": os.getenv("GROQ_API_KEY", ""),
        }
        self.clock = clock
        self.sleep = sleep
        self.retries = config.settings.retries if retries is None else retries

    @classmethod
    def from_config(cls, cache_path: Path = BACKEND / ".cache" / "llm.sqlite3") -> "Gateway":
        config = load_config()
        return cls(config, cache_path)

    def generate(
        self, role: str, text: str, prompt_version: str, *,
        max_output_tokens: int = 256, input_tokens: int | None = None, fallback: bool = True,
    ) -> Result:
        return self._run(role, "chat", text, prompt_version, max_output_tokens, input_tokens, fallback)

    def embed(
        self, text: str, prompt_version: str = "embedding-v1", *, input_tokens: int | None = None,
    ) -> Result:
        return self._run("embedding", "embedding", text, prompt_version, 0, input_tokens, False)

    @staticmethod
    def _key(spec: ModelConfig, kind: str, version: str, text: str, output: int) -> str:
        return hashlib.sha256(json.dumps(
            [spec.provider, spec.model, kind, version, text, output],
            ensure_ascii=False, separators=(",", ":"),
        ).encode()).hexdigest()

    def embed_batch(
        self, texts: list[str], prompt_version: str = "embedding-v1"
    ) -> list[Result]:
        """One Gemini batch request, with per-input quota accounting and no retry."""
        spec = self.config.models["embedding"]
        if spec.kind != "embedding" or spec.provider != "gemini":
            raise GatewayError("Batch embeddings require a Gemini embedding role")
        keys = [self._key(spec, "embedding", prompt_version, text, 0) for text in texts]
        results = [self.store.get(key) for key in keys]
        missing = [i for i, result in enumerate(results) if result is None]
        if not missing:
            return results
        key = self.credentials.get("gemini")
        if not key:
            raise GatewayError("Gemini credentials are not configured")
        budget = sum(len(texts[i].encode()) + self.config.settings.token_overhead for i in missing)
        call_id, delay = self.store.reserve(spec, self.clock(), budget, len(missing))
        while call_id is None:
            self.sleep(delay)
            call_id, delay = self.store.reserve(spec, self.clock(), budget, len(missing))
        body = {"requests": [
            {"model": f"models/{spec.model}", "content": {"parts": [{"text": texts[i]}]}}
            for i in missing
        ]}
        try:
            response = self.client.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{spec.model}:batchEmbedContents",
                json=body, headers={"x-goog-api-key": key},
                timeout=self.config.settings.timeout_seconds,
            )
        except httpx.TransportError:
            raise GatewayError("Embedding batch transport failed") from None
        if not response.is_success:
            raise GatewayError(f"Embedding batch returned HTTP {response.status_code}")
        try:
            data = response.json()
            vectors = data["embeddings"]
            if len(vectors) != len(missing):
                raise ValueError("Batch size mismatch")
            for i, vector in zip(missing, vectors, strict=True):
                result = Result(model=spec.model, provider=spec.provider, vector=vector["values"])
                if not result.vector:
                    raise ValueError("Empty embedding")
                results[i] = result
            for i in missing:
                self.store.put(keys[i], results[i])
        except (KeyError, TypeError, ValueError):
            raise GatewayError("Invalid embedding batch response") from None
        logger.info("llm embedding batch provider=%s model=%s inputs=%s",
                    spec.provider, spec.model, len(missing))
        return results

    def _run(
        self, role: str, kind: str, text: str, version: str, output: int,
        input_tokens: int | None, fallback: bool,
    ) -> Result:
        if output < 0 or (input_tokens is not None and input_tokens < 0):
            raise ValueError("Token budgets must be nonnegative")
        roles = [role] + (self.config.fallbacks.get(role, []) if fallback and kind == "chat" else [])
        last_error: GatewayError = GatewayError("No model available")
        for candidate in roles:
            spec = self.config.models.get(candidate)
            if spec is None or spec.kind != kind:
                raise GatewayError("Unknown role or incompatible model kind")
            if not spec.model:
                last_error = GatewayError("Model is not configured")
                continue
            key = self._key(spec, kind, version, text, output)
            cached = self.store.get(key)
            if cached is not None:
                logger.info("llm cache hit provider=%s model=%s", spec.provider, spec.model)
                return cached
            # UTF-8 bytes give a conservative estimate for ordinary text. Callers may
            # supply a tokenizer count when available.
            estimate = len(text.encode()) if input_tokens is None else input_tokens
            budget = estimate + output + self.config.settings.token_overhead
            for attempt in range(self.retries + 1):
                try:
                    call_id, delay = self.store.reserve(spec, self.clock(), budget)
                    while call_id is None:
                        self.sleep(delay)
                        call_id, delay = self.store.reserve(spec, self.clock(), budget)
                    started = self.clock()
                    result = self._request(spec, kind, text, output)
                    self.store.reconcile(call_id, result.tokens)
                    self.store.put(key, result)
                    logger.info(
                        "llm success provider=%s model=%s tokens=%s elapsed_ms=%s version=%s",
                        spec.provider, spec.model, result.tokens,
                        round((self.clock() - started) * 1000), version,
                    )
                    return result
                except QuotaExceeded as exc:
                    last_error = exc
                    break
                except _TransientError:
                    last_error = GatewayError("Provider temporarily unavailable")
                    if attempt < self.retries:
                        self.sleep(self.config.settings.retry_delay_seconds * (2 ** attempt))
                except GatewayError as exc:
                    last_error = exc
                    break
            logger.warning("llm candidate failed provider=%s model=%s", spec.provider, spec.model)
        raise last_error from None

    def _request(self, spec: ModelConfig, kind: str, text: str, output: int) -> Result:
        headers = {}
        if spec.provider == "gemini":
            key = self.credentials.get("gemini")
            if not key:
                raise GatewayError("Gemini credentials are not configured")
            headers["x-goog-api-key"] = key
            method = "embedContent" if kind == "embedding" else "generateContent"
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{spec.model}:{method}"
            content = {"parts": [{"text": text}]}
            body = {"content": content, "model": f"models/{spec.model}"} if kind == "embedding" else {
                "contents": [content], "generationConfig": {"maxOutputTokens": output},
            }
        elif spec.provider == "groq":
            if kind != "chat":
                raise GatewayError("Groq embedding is not supported")
            key = self.credentials.get("groq")
            if not key:
                raise GatewayError("Groq credentials are not configured")
            headers["Authorization"] = f"Bearer {key}"
            url = "https://api.groq.com/openai/v1/chat/completions"
            body = {"model": spec.model, "messages": [{"role": "user", "content": text}],
                    "max_completion_tokens": output}
        else:
            base = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
            url = base + ("/api/embed" if kind == "embedding" else "/api/chat")
            body = {"model": spec.model, "input": text} if kind == "embedding" else {
                "model": spec.model, "messages": [{"role": "user", "content": text}],
                "stream": False, "options": {"num_predict": output},
            }
        try:
            response = self.client.post(
                url, json=body, headers=headers, timeout=self.config.settings.timeout_seconds
            )
        except httpx.TransportError:
            raise _TransientError() from None
        if response.status_code == 429 or response.status_code >= 500:
            raise _TransientError()
        if not response.is_success:
            raise GatewayError(f"Provider returned HTTP {response.status_code}")
        try:
            data = response.json()
            if spec.provider == "gemini":
                usage = data.get("usageMetadata", {})
                tokens = usage.get("totalTokenCount", usage.get("promptTokenCount", 0))
                if kind == "embedding":
                    return Result(model=spec.model, provider=spec.provider,
                                  vector=data["embedding"]["values"], tokens=tokens)
                content = "".join(part.get("text", "") for part in
                                  data["candidates"][0]["content"]["parts"])
            elif spec.provider == "groq":
                tokens = data.get("usage", {}).get("total_tokens", 0)
                content = data["choices"][0]["message"]["content"]
            else:
                tokens = data.get("prompt_eval_count", 0) + data.get("eval_count", 0)
                if kind == "embedding":
                    return Result(model=spec.model, provider=spec.provider,
                                  vector=data["embeddings"][0], tokens=tokens)
                content = data["message"]["content"]
            if not content:
                raise ValueError("Empty response")
            return Result(model=spec.model, provider=spec.provider, text=content, tokens=tokens)
        except (KeyError, IndexError, TypeError, ValueError):
            raise GatewayError("Invalid provider response") from None


class _TransientError(GatewayError):
    pass
