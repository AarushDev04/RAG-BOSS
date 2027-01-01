import numpy as np
from fastapi.testclient import TestClient

from app.main import app
from app.rag.hybrid import HybridRAG
from app.rag.import_hotpot import chunk_sentences
from app.schemas.rag import CorpusChunk


class FakeGateway:
    def embed(self, text):
        from app.llm.gateway import Result

        return Result(model="fixture", provider="fake", vector=[1.0, 0.0, 0.0])

    def generate(self, role, text, version, **kwargs):
        from app.llm.gateway import Result

        return Result(model="fixture", provider="fake", text="Alpha relates to Beta [a].")


def sample_rag():
    chunks = [
        CorpusChunk(chunk_id="a", doc_id="d1", title="Alpha", text="Alpha relates to Beta.",
                    source_url="https://example.org/alpha"),
        CorpusChunk(chunk_id="b", doc_id="d2", title="Beta", text="Beta is a city.",
                    source_url="https://example.org/beta"),
        CorpusChunk(chunk_id="c", doc_id="d3", title="Gamma", text="Gamma is a river.",
                    source_url="https://example.org/gamma"),
    ]
    return HybridRAG(chunks, np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float),
                     FakeGateway())


def test_chunking_preserves_text_and_bounds():
    chunks = chunk_sentences(["one two.", "three four.", "five six."], max_chars=16)
    assert all(len(chunk) <= 16 for chunk in chunks)
    assert " ".join(chunks) == "one two. three four. five six."


def test_channels_and_trace():
    rag = sample_rag()
    for channel in ("vector", "bm25", "graph", "fusion", "rerank"):
        hits = rag.search("Alpha", channel, 2)
        assert hits
        assert all(hit.rank >= 1 for hit in hits)
    trace = rag.run("Alpha")
    assert set(trace.stages) == {"router", "vector", "bm25", "graph", "fusion", "rerank",
                                 "context", "generation"}
    assert trace.citations == ["a"]
    assert trace.chunks["a"].text == "Alpha relates to Beta."


def test_endpoints():
    from app.api.rag import get_rag

    app.dependency_overrides[get_rag] = sample_rag
    try:
        client = TestClient(app)
        replay = client.post("/replay", json={"query": "Alpha", "channel": "bm25", "k": 2})
        assert replay.status_code == 200
        assert replay.json()["hits"][0]["chunk_id"] == "a"
        search = client.get("/corpus/search", params={"q": "Alpha", "limit": 2})
        assert search.status_code == 200
        assert search.json()["chunks"][0]["chunk_id"] == "a"
        demo = client.post("/v1/demo/run", json={"question": "Alpha"})
        assert demo.status_code == 200
        assert demo.json()["citations"] == ["a"]
        assert client.post("/replay", json={"query": "Alpha", "channel": "bad"}).status_code == 422
    finally:
        app.dependency_overrides.clear()


def test_committed_corpus_loads_without_provider_calls():
    rag = HybridRAG.from_disk()
    assert len(rag.chunks) >= 200
    assert len(rag.vectors) == len(rag.chunks)
    assert rag.graph.number_of_edges() > 0
    assert rag.search(rag.chunks[0].title, "bm25", 3)
