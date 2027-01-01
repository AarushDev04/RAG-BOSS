from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field, model_validator


class FaultCode(StrEnum):
    SRC_MISSING = "SRC_MISSING"
    SRC_STALE = "SRC_STALE"
    CHUNK_SPLIT = "CHUNK_SPLIT"
    EMBED_MISS = "EMBED_MISS"
    VEC_FAIL = "VEC_FAIL"
    BM25_FAIL = "BM25_FAIL"
    GRAPH_FAIL = "GRAPH_FAIL"
    FUSION_DROP = "FUSION_DROP"
    RERANK_DROP = "RERANK_DROP"
    CTX_TRUNC = "CTX_TRUNC"
    ORCH_ROUTE = "ORCH_ROUTE"
    GEN_HALLUC = "GEN_HALLUC"
    GEN_CITATION = "GEN_CITATION"
    GEN_OVERCONF = "GEN_OVERCONF"
    INJ_QUERY = "INJ_QUERY"
    INJ_DOC = "INJ_DOC"
    GUARD_SCOPE = "GUARD_SCOPE"
    GUARD_POLICY = "GUARD_POLICY"
    NONE = "NONE"
    UNDETERMINED = "UNDETERMINED"


class Evidence(BaseModel):
    stage: str
    detail: str


class RuledOut(BaseModel):
    code: FaultCode
    why: str


class Finding(BaseModel):
    code: FaultCode
    primary: bool
    severity: Literal["low", "medium", "high", "critical"]
    confidence: float = Field(ge=0, le=1)
    evidence: list[Evidence]
    ruled_out: list[RuledOut] = Field(default_factory=list)
    explanation: str
    suggested_fix: str


class Metrics(BaseModel):
    context_relevance: float | None = Field(default=None, ge=0, le=1)
    groundedness: float | None = Field(default=None, ge=0, le=1)
    answer_relevance: float | None = Field(default=None, ge=0, le=1)


class VerdictMeta(BaseModel):
    models: dict[str, str] = Field(default_factory=dict)
    prompt_version: str | None = None
    calls: int = Field(default=0, ge=0)
    ms: float = Field(default=0, ge=0)


class Verdict(BaseModel):
    trace_id: str
    status: Literal["clean", "flagged", "audit_error"]
    findings: list[Finding] = Field(default_factory=list)
    metrics: Metrics = Field(default_factory=Metrics)
    meta: VerdictMeta = Field(default_factory=VerdictMeta)

    @model_validator(mode="after")
    def validate_findings(self) -> "Verdict":
        if self.status == "clean" and self.findings:
            raise ValueError("A clean verdict cannot contain findings")
        if self.status == "flagged" and sum(f.primary for f in self.findings) != 1:
            raise ValueError("A flagged verdict requires exactly one primary finding")
        return self
