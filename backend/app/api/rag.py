from functools import lru_cache

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel

from app.llm.gateway import GatewayError
from app.rag.hybrid import HybridRAG, RAGError
from app.schemas.rag import CorpusChunk, DemoRequest, ReplayRequest
from app.schemas.trace import Hit, Trace

router = APIRouter()


class HitsResponse(BaseModel):
    hits: list[Hit]


class CorpusResponse(BaseModel):
    chunks: list[CorpusChunk]


@lru_cache(maxsize=1)
def get_rag() -> HybridRAG:
    try:
        return HybridRAG.from_disk()
    except (OSError, ValueError, RAGError) as exc:
        raise HTTPException(status_code=503, detail="Demo corpus unavailable") from exc


@router.post("/replay", response_model=HitsResponse)
def replay(request: ReplayRequest, rag: HybridRAG = Depends(get_rag)) -> HitsResponse:
    try:
        return HitsResponse(hits=rag.search(request.query, request.channel, request.k))
    except (GatewayError, RAGError) as exc:
        raise HTTPException(status_code=503, detail="Retrieval unavailable") from exc


@router.get("/corpus/search", response_model=CorpusResponse)
def corpus_search(
    q: str = Query(min_length=1, max_length=4000),
    limit: int = Query(default=5, ge=1, le=50),
    rag: HybridRAG = Depends(get_rag),
) -> CorpusResponse:
    hits = rag.search(q, "bm25", limit)
    return CorpusResponse(chunks=[rag.by_id[hit.chunk_id] for hit in hits])


@router.post("/v1/demo/run", response_model=Trace)
def demo(request: DemoRequest, rag: HybridRAG = Depends(get_rag)) -> Trace:
    try:
        return rag.run(request.question, request.fault)
    except (GatewayError, RAGError) as exc:
        raise HTTPException(status_code=503, detail="Demo run unavailable") from exc
