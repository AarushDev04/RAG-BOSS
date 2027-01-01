from typing import Literal

from pydantic import BaseModel, Field


class CorpusChunk(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    text: str
    source_url: str


Channel = Literal["vector", "bm25", "graph", "fusion", "rerank"]


class ReplayRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    channel: Channel
    k: int = Field(default=5, ge=1, le=50)


class DemoRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
