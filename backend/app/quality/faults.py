from app.schemas.quality import RetrievalFault
from app.schemas.trace import Stage, Trace

CHANNELS = {"VEC_FAIL": "vector", "BM25_FAIL": "bm25", "GRAPH_FAIL": "graph"}


def stage_switch(name: str, stage: Stage, fault: RetrievalFault | None) -> Stage:
    if fault in CHANNELS and CHANNELS[fault] == name:
        return Stage(status="error", error="timeout", hits=[])
    if (fault, name) in {("FUSION_DROP", "fusion"), ("RERANK_DROP", "rerank")}:
        return Stage(status="ok", hits=[])
    if fault == "ORCH_ROUTE" and name == "router":
        return Stage(status="ok", route="bm25", ms=0)
    if fault == "CTX_TRUNC" and name == "context":
        return stage.model_copy(update={"chunk_ids": (stage.chunk_ids or [])[:1], "truncated": True})
    return stage


def plant_fault(trace: Trace, fault: RetrievalFault) -> Trace:
    """Apply stage switches to a recorded trace for offline fixtures."""
    stages = {name: stage_switch(name, stage, fault) for name, stage in (trace.stages or {}).items()}
    return trace.model_copy(update={"stages": stages})
