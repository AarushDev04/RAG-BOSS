from typing import Literal

from pydantic import BaseModel, Field, model_validator

from app.schemas.quality import RetrievalFault


class CorpusChunk(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    text: str
    source_url: str


class Checkpoint(BaseModel):
    model: str
    fingerprint: str
    chunk_ids: list[str]

    @model_validator(mode="after")
    def unique_ids(self) -> "Checkpoint":
        if len(set(self.chunk_ids)) != len(self.chunk_ids):
            raise ValueError("Duplicate checkpoint chunk IDs")
        return self


Channel = Literal["vector", "bm25", "graph", "fusion", "rerank"]


class ReplayRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    channel: Channel
    k: int = Field(default=5, ge=1, le=50)


class DemoRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    fault: RetrievalFault | None = None
