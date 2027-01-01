import json
import re
import time
import tomllib
import uuid
from collections.abc import Callable

import networkx as nx
import numpy as np
from pydantic import BaseModel, Field
from rank_bm25 import BM25Okapi

from app.llm.gateway import Gateway
from app.quality.faults import CHANNELS, stage_switch
from app.rag.import_hotpot import ROOT
from app.rag.precompute import CORPUS, corpus_hash, read_chunks
from app.schemas.rag import Channel, CorpusChunk
from app.schemas.quality import RetrievalFault
from app.schemas.trace import Chunk, Hit, Stage, Trace


class RAGError(RuntimeError):
    pass


class Settings(BaseModel):
    candidate_k: int = Field(gt=0)
    context_k: int = Field(gt=0)
    graph_seeds: int = Field(gt=0)
    graph_decay: float = Field(ge=0, le=1)
    fusion_constant: int = Field(gt=0)
    lexical_weight: float = Field(ge=0, le=1)
    generation_role: str
    prompt_version: str
    max_output_tokens: int = Field(gt=0)


def load_settings() -> Settings:
    with (ROOT / "backend/config/rag.toml").open("rb") as handle:
        return Settings.model_validate(tomllib.load(handle))


def tokenize(text: str) -> list[str]:
    return re.findall(r"[^\W_]+", text.casefold(), flags=re.UNICODE)


class HybridRAG:
    def __init__(
        self, chunks: list[CorpusChunk], vectors: np.ndarray, gateway: Gateway,
        settings: Settings | None = None,
    ):
        if not chunks or vectors.ndim != 2 or len(chunks) != len(vectors):
            raise RAGError("Corpus and embedding dimensions do not match")
        if len({chunk.chunk_id for chunk in chunks}) != len(chunks):
            raise RAGError("Duplicate chunk IDs")
        self.chunks = chunks
        self.by_id = {chunk.chunk_id: chunk for chunk in chunks}
        self.gateway = gateway
        self.settings = settings or load_settings()
        matrix = np.asarray(vectors, dtype=np.float32)
        norms = np.sqrt(np.sum(matrix * matrix, axis=1))
        if not np.isfinite(matrix).all() or np.any(norms == 0):
            raise RAGError("Invalid corpus embeddings")
        self.vectors = matrix / norms[:, None]
        self.tokens = [tokenize(f"{c.title} {c.text}") for c in chunks]
        self.bm25 = BM25Okapi(self.tokens)
        self.graph = self._build_graph()

    def _build_graph(self) -> nx.DiGraph:
        graph = nx.DiGraph()
        graph.add_nodes_from(c.chunk_id for c in self.chunks)
        titles = {c.title.casefold(): [] for c in self.chunks}
        for chunk in self.chunks:
            titles[chunk.title.casefold()].append(chunk.chunk_id)
        patterns = [
            (re.compile(r"(?<!\w)" + re.escape(title) + r"(?!\w)"), ids)
            for title, ids in titles.items() if title
        ]
        for chunk in self.chunks:
            text = chunk.text.casefold()
            for pattern, ids in patterns:
                if pattern.search(text):
                    for target in ids:
                        if target != chunk.chunk_id:
                            graph.add_edge(chunk.chunk_id, target)
        return graph

    def _rank(self, scores: dict[str, float], k: int) -> list[Hit]:
        order = sorted(scores, key=lambda key: (-scores[key], key))[:k]
        return [Hit(chunk_id=key, score=float(scores[key]), rank=i + 1)
                for i, key in enumerate(order)]

    def _vector(self, query: str, k: int) -> list[Hit]:
        vector = self.gateway.embed(query).vector
        if vector is None:
            raise RAGError("Embedding response has no vector")
        q = np.asarray(vector, dtype=np.float32)
        if q.shape != (self.vectors.shape[1],) or not np.isfinite(q).all():
            raise RAGError("Query embedding dimension does not match corpus")
        norm = np.sqrt(np.sum(q * q))
        if norm == 0:
            raise RAGError("Query embedding is zero")
        scores = np.einsum("ij,j->i", self.vectors, q / norm, optimize=False)
        return self._rank({c.chunk_id: float(s) for c, s in zip(self.chunks, scores)}, k)

    def _lexical(self, query: str, k: int) -> list[Hit]:
        words = tokenize(query)
        if not words:
            return []
        scores = self.bm25.get_scores(words)
        terms = set(words)
        return self._rank({
            chunk.chunk_id: float(score)
            for chunk, tokens, score in zip(self.chunks, self.tokens, scores, strict=True)
            if terms.intersection(tokens)
        }, k)

    def _graph(self, lexical: list[Hit], k: int) -> list[Hit]:
        seeds = lexical[:self.settings.graph_seeds]
        scores: dict[str, float] = {}
        for seed in seeds:
            weight = 1 / seed.rank
            scores[seed.chunk_id] = scores.get(seed.chunk_id, 0) + weight
            neighbors = set(self.graph.successors(seed.chunk_id))
            neighbors.update(self.graph.predecessors(seed.chunk_id))
            for neighbor in neighbors:
                scores[neighbor] = scores.get(neighbor, 0) + weight * self.settings.graph_decay
        return self._rank(scores, k)

    def _fusion(self, channels: list[list[Hit]], k: int) -> list[Hit]:
        scores: dict[str, float] = {}
        for hits in channels:
            for hit in hits:
                scores[hit.chunk_id] = scores.get(hit.chunk_id, 0) + (
                    1 / (self.settings.fusion_constant + hit.rank)
                )
        return self._rank(scores, k)

    def _rerank(self, query: str, hits: list[Hit], k: int) -> list[Hit]:
        terms = set(tokenize(query))
        peak = max((hit.score or 0 for hit in hits), default=1) or 1
        weight = self.settings.lexical_weight
        scores = {}
        for hit in hits:
            chunk = self.by_id[hit.chunk_id]
            overlap = len(terms.intersection(tokenize(f"{chunk.title} {chunk.text}")))
            coverage = overlap / max(1, len(terms))
            scores[hit.chunk_id] = (1 - weight) * (hit.score or 0) / peak + weight * coverage
        return self._rank(scores, k)

    def _pipeline(
        self, query: str, k: int, through: Channel, fault: RetrievalFault | None = None,
    ) -> dict[str, Stage]:
        stages = {}

        def record(name: str, operation: Callable[[], list[Hit]]) -> list[Hit]:
            start = time.perf_counter()
            if fault in CHANNELS and CHANNELS[fault] == name:
                stages[name] = stage_switch(name, Stage(), fault)
                return []
            if fault == "ORCH_ROUTE" and name in {"vector", "graph"}:
                stages[name] = Stage(status="skipped", hits=[])
                return []
            hits = operation()
            stage = Stage(status="ok", ms=(time.perf_counter() - start) * 1000, hits=hits)
            stages[name] = stage_switch(name, stage, fault)
            return stages[name].hits or []

        vector = record("vector", lambda: self._vector(query, k))
        lexical = record("bm25", lambda: self._lexical(query, k))
        graph = record("graph", lambda: self._graph(lexical, k))
        fused = record("fusion", lambda: self._fusion([vector, lexical, graph], k))
        if through == "rerank":
            record("rerank", lambda: self._rerank(query, fused, k))
        return stages

    def search(self, query: str, channel: Channel, k: int) -> list[Hit]:
        if channel == "vector":
            return self._vector(query, k)
        if channel == "bm25":
            return self._lexical(query, k)
        if channel == "graph":
            return self._graph(self._lexical(query, self.settings.graph_seeds), k)
        stages = self._pipeline(query, max(k, self.settings.candidate_k), channel)
        return (stages[channel].hits or [])[:k]

    def run(self, query: str, fault: RetrievalFault | None = None) -> Trace:
        stages = {"router": Stage(status="ok", route="hybrid", ms=0)}
        stages["router"] = stage_switch("router", stages["router"], fault)
        stages.update(self._pipeline(query, self.settings.candidate_k, "rerank", fault))
        selected = (stages["rerank"].hits or [])[:self.settings.context_k]
        ids = [hit.chunk_id for hit in selected]
        stages["context"] = stage_switch(
            "context", Stage(status="ok", chunk_ids=ids, truncated=False), fault,
        )
        ids = stages["context"].chunk_ids or []
        passages = [{"id": key, "text": self.by_id[key].text} for key in ids]
        prompt_path = ROOT / "prompts" / self.settings.prompt_version / "demo_answer.txt"
        prompt = prompt_path.read_text(encoding="utf-8") + "\n" + json.dumps({
            "question": query, "passages": passages,
        }, ensure_ascii=False)
        start = time.perf_counter()
        result = self.gateway.generate(
            self.settings.generation_role, prompt, self.settings.prompt_version,
            max_output_tokens=self.settings.max_output_tokens,
        ) if ids else None
        answer = (result.text or "") if result else ""
        citations = list(dict.fromkeys(re.findall(r"\[([^\[\]\s]+)\]", answer)))
        if ids and (not citations or any(key not in ids for key in citations)):
            raise RAGError("Generated answer has missing or unknown citations")
        stages["generation"] = Stage(
            status="ok" if result else "skipped", ms=(time.perf_counter() - start) * 1000,
            model=result.model if result else None,
        )
        referenced = set(ids)
        for stage in stages.values():
            referenced.update(hit.chunk_id for hit in (stage.hits or []))
        chunks = {
            key: Chunk(doc_id=self.by_id[key].doc_id, text=self.by_id[key].text)
            for key in sorted(referenced)
        }
        return Trace(
            trace_id=str(uuid.uuid4()), query=query, answer=answer, stages=stages, chunks=chunks,
            citations=citations, context_text="" if not ids else None, metadata={
                "sources": {key: self.by_id[key].source_url for key in sorted(referenced)},
                "generation_model": result.model if result else None,
                "prompt_version": self.settings.prompt_version,
            },
        )

    @classmethod
    def from_disk(cls) -> "HybridRAG":
        manifest = json.loads((CORPUS / "embeddings.json").read_text(encoding="utf-8"))
        if manifest["corpus_sha256"] != corpus_hash(CORPUS / "chunks.jsonl"):
            raise RAGError("Corpus hash differs from embedding manifest")
        gateway = Gateway.from_config()
        if manifest["model"] != gateway.config.models["embedding"].model:
            raise RAGError("Configured embedding model differs from corpus model")
        vectors = np.load(CORPUS / "embeddings.npy", allow_pickle=False)
        if list(vectors.shape) != manifest["shape"]:
            raise RAGError("Embedding shape differs from manifest")
        return cls(read_chunks(), vectors, gateway)
