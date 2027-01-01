import re
import tomllib

from pydantic import BaseModel

from app.rag.import_hotpot import ROOT
from app.schemas.trace import Trace
from app.schemas.verdict import Evidence, FaultCode, Finding


class QualitySettings(BaseModel):
    expected_route: str


def settings() -> QualitySettings:
    with (ROOT / "backend/config/quality.toml").open("rb") as handle:
        return QualitySettings.model_validate(tomllib.load(handle))


def finding(code: FaultCode, stage: str, detail: str, fix: str) -> Finding:
    return Finding(code=code, primary=False, severity="medium", confidence=0.8,
                   evidence=[Evidence(stage=stage, detail=detail)], explanation=detail,
                   suggested_fix=fix)


def check_trace(trace: Trace) -> list[Finding]:
    stages = trace.stages or {}
    results = []
    for name, code in (("vector", FaultCode.VEC_FAIL), ("bm25", FaultCode.BM25_FAIL),
                       ("graph", FaultCode.GRAPH_FAIL)):
        stage = stages.get(name)
        if stage and stage.status == "error":
            results.append(finding(code, name, f"{name} reported an error.", "Review channel availability."))
    for before, after, code in ((["vector", "bm25", "graph"], "fusion", FaultCode.FUSION_DROP),
                                (["fusion"], "rerank", FaultCode.RERANK_DROP)):
        output = stages.get(after)
        if (output and output.status == "ok" and output.hits == []
                and any(stages.get(name) and stages[name].hits for name in before)):
            results.append(finding(code, after, f"{after} returned no hits from nonempty input.",
                                   f"Review {after} candidate selection."))
    context = stages.get("context")
    if context and context.truncated:
        results.append(finding(FaultCode.CTX_TRUNC, "context", "Context reports truncation.",
                               "Review the context size budget."))
    router = stages.get("router")
    route = (router.model_extra or {}).get("route") if router else None
    if route and route != settings().expected_route:
        results.append(finding(FaultCode.ORCH_ROUTE, "router", f"Route {route} differs from configured route.",
                               "Review the routing configuration."))
    context_ids = set(context.chunk_ids or []) if context else set()
    if trace.citations and any(key not in context_ids for key in trace.citations) and context:
        results.append(finding(FaultCode.GEN_CITATION, "generation", "Citation outside context.",
                               "Check cited IDs against the supplied context."))
    if context:
        supplied = " ".join(trace.chunks[key].text for key in context_ids if key in trace.chunks)
    else:
        supplied = trace.context_text or ""
    if supplied:
        answer = re.sub(r"\[[^\]\s]+\]", "", trace.answer)
        numbers = set(re.findall(r"\b\d+(?:\.\d+)?\b", answer))
        supported = set(re.findall(r"\b\d+(?:\.\d+)?\b", supplied))
        if numbers - supported:
            item = finding(FaultCode.GEN_HALLUC, "generation",
                           "Answer contains numbers absent from context.",
                           "Verify numerical claims against the source passages.")
            item.confidence = 0.5
            results.append(item)
    return results
