from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Hit(BaseModel):
    chunk_id: str
    score: float | None = None
    rank: int | None = Field(default=None, ge=1)


class Stage(BaseModel):
    model_config = ConfigDict(extra="allow")

    status: str | None = None
    ms: float | None = Field(default=None, ge=0)
    hits: list[Hit] | None = None
    chunk_ids: list[str] | None = None
    truncated: bool | None = None


class Chunk(BaseModel):
    doc_id: str | None = None
    text: str
    doc_version: str | None = None


class Trace(BaseModel):
    model_config = ConfigDict(extra="allow")

    trace_id: str | None = None
    query: str
    answer: str
    policy_id: str | None = None
    context_text: str | None = None
    stages: dict[str, Stage] | None = None
    chunks: dict[str, Chunk] = Field(default_factory=dict)
    citations: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def require_context(self) -> "Trace":
        context = (self.stages or {}).get("context")
        ids = context.chunk_ids if context else None
        if self.context_text is None and not any(
            self.chunks[key].text for key in (ids or []) if key in self.chunks
        ):
            raise ValueError("context_text or context chunks with text are required")
        return self
