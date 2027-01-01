import httpx
import pytest

from app.llm.config import GatewayConfig
from app.llm.gateway import Gateway, GatewayError, QuotaExceeded, Store


class Clock:
    def __init__(self):
        self.now = 1_800_000_000.0

    def time(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def config():
    return GatewayConfig.model_validate({
        "models": {
            "judge": {"provider": "gemini", "model": "test-gemini", "rpm": 2, "rpd": 3,
                      "tpm": 1000},
            "backup": {"provider": "groq", "model": "test-groq", "rpm": 10, "rpd": 5,
                       "tpm": 1000},
            "embedding": {"provider": "gemini", "model": "test-embedding", "rpm": 10,
                          "rpd": 5, "tpm": 1000, "kind": "embedding"},
            "local": {"provider": "ollama", "model": "test-local", "rpm": 10,
                      "rpd": 5, "tpm": 1000},
        },
        "fallbacks": {"judge": ["backup"]},
    })


def test_cache_pacing_and_persistent_quota(tmp_path):
    clock = Clock()
    calls = []

    def respond(request):
        calls.append(request)
        return httpx.Response(200, json={
            "candidates": [{"content": {"parts": [{"text": "answer"}]}}],
            "usageMetadata": {"totalTokenCount": 12},
        })

    client = httpx.Client(transport=httpx.MockTransport(respond))
    gateway = Gateway(config(), tmp_path / "cache.db", client=client, clock=clock.time,
                      sleep=clock.sleep, credentials={"gemini": "test"})
    first = gateway.generate("judge", "one", "v1", max_output_tokens=10)
    assert gateway.generate("judge", "one", "v1", max_output_tokens=10).cached
    assert first.text == "answer"
    gateway.generate("judge", "two", "v1", max_output_tokens=10)
    gateway.generate("judge", "three", "v1", max_output_tokens=10)
    assert len(calls) == 3
    assert clock.now >= 1_800_000_060
    reopened = Gateway(config(), tmp_path / "cache.db", client=client, clock=clock.time,
                       sleep=clock.sleep, credentials={"gemini": "test"})
    assert reopened.generate("judge", "one", "v1", max_output_tokens=10).cached
    with pytest.raises(QuotaExceeded):
        reopened.generate("judge", "four", "v1", max_output_tokens=10, fallback=False)


def test_retry_then_fallback_and_single_embedding(tmp_path):
    clock = Clock()
    hosts = []

    def respond(request):
        hosts.append(request.url.host)
        if request.url.host == "api.groq.com":
            return httpx.Response(200, json={"choices": [{"message": {"content": "backup"}}]})
        return httpx.Response(503)

    gateway = Gateway(config(), tmp_path / "cache.db",
                      client=httpx.Client(transport=httpx.MockTransport(respond)),
                      clock=clock.time, sleep=clock.sleep,
                      credentials={"gemini": "test", "groq": "test"}, retries=1)
    assert gateway.generate("judge", "question", "v1", max_output_tokens=10).model == "test-groq"
    assert len(hosts) == 3
    with pytest.raises(GatewayError):
        gateway.embed("question")
    assert hosts[-2:] == ["generativelanguage.googleapis.com"] * 2


def test_ollama_chat_and_invalid_fallback(tmp_path):
    client = httpx.Client(transport=httpx.MockTransport(
        lambda request: httpx.Response(200, json={"message": {"content": "local"}})
    ))
    gateway = Gateway(config(), tmp_path / "cache.db", client=client)
    assert gateway.generate("local", "question", "v1", max_output_tokens=10).text == "local"
    data = config().model_dump()
    data["fallbacks"]["embedding"] = ["backup"]
    with pytest.raises(ValueError):
        GatewayConfig.model_validate(data)


def test_embedding_usage_and_cache(tmp_path):
    calls = []

    def respond(request):
        calls.append(request)
        return httpx.Response(200, json={
            "embedding": {"values": [0.25, 0.5]},
            "usageMetadata": {"promptTokenCount": 4},
        })

    gateway = Gateway(config(), tmp_path / "cache.db",
                      client=httpx.Client(transport=httpx.MockTransport(respond)),
                      credentials={"gemini": "test"})
    result = gateway.embed("example")
    assert result.vector == [0.25, 0.5]
    assert result.tokens == 4
    assert gateway.embed("example").cached
    assert len(calls) == 1


def test_daily_quota_spans_midnight(tmp_path):
    store = Store(tmp_path / "quota.db")
    spec = config().models["judge"].model_copy(update={"rpd": 1})
    midnight = 86400 * 21000
    store.reserve(spec, midnight - 1, 10)
    with pytest.raises(QuotaExceeded):
        store.reserve(spec, midnight + 1, 10)


def test_embedding_batch_is_separate_and_cached(tmp_path):
    requests = []

    def respond(request):
        import json

        body = json.loads(request.content)
        requests.append(body)
        assert request.url.path.endswith(":batchEmbedContents")
        assert len(body["requests"]) == 2
        return httpx.Response(200, json={"embeddings": [{"values": [1, 0]}, {"values": [0, 1]}]})

    gateway = Gateway(config(), tmp_path / "cache.db",
                      client=httpx.Client(transport=httpx.MockTransport(respond)),
                      credentials={"gemini": "test"})
    results = gateway.embed_batch(["first", "second"])
    assert [result.vector for result in results] == [[1, 0], [0, 1]]
    assert all(result.cached for result in gateway.embed_batch(["first", "second"]))
    assert len(requests) == 1
