from typing import Literal

from pydantic import BaseModel, Field

from app.schemas.verdict import FaultCode, Metrics

RetrievalFault = Literal[
    "VEC_FAIL", "BM25_FAIL", "GRAPH_FAIL", "FUSION_DROP", "RERANK_DROP", "CTX_TRUNC", "ORCH_ROUTE"
]


class DevLabel(BaseModel):
    trace_id: str
    codes: list[FaultCode]


class JudgeMetrics(Metrics):
    context_relevance: float = Field(ge=0, le=1)
    groundedness: float = Field(ge=0, le=1)
    answer_relevance: float = Field(ge=0, le=1)


class JudgeResponse(BaseModel):
    metrics: JudgeMetrics
    findings: list[FaultCode] = Field(default_factory=list)
    evidence: list[str] = Field(default_factory=list)
