import pytest

from app.schemas.trace import Chunk, Stage, Trace
from app.schemas.verdict import FaultCode
from app.quality.checks import check_trace
from app.quality.faults import plant_fault


def example():
    return Trace(trace_id="fixture", query="Which city?", answer="A city [a]", citations=["a"],
                 chunks={"a": Chunk(text="A city."), "b": Chunk(text="Another city.")},
                 stages={"router": Stage(status="ok", route="hybrid"),
                         "vector": Stage(status="ok", hits=[{"chunk_id": "a", "rank": 1}]),
                         "bm25": Stage(status="ok", hits=[{"chunk_id": "b", "rank": 1}]),
                         "graph": Stage(status="ok", hits=[{"chunk_id": "a", "rank": 1}]),
                         "fusion": Stage(status="ok", hits=[{"chunk_id": "a", "rank": 1}]),
                         "rerank": Stage(status="ok", hits=[{"chunk_id": "a", "rank": 1}]),
                         "context": Stage(status="ok", chunk_ids=["a"], truncated=False)})


@pytest.mark.parametrize("code", ["VEC_FAIL", "BM25_FAIL", "GRAPH_FAIL", "FUSION_DROP",
                                   "RERANK_DROP", "CTX_TRUNC", "ORCH_ROUTE"])
def test_planted_fault_detected(code):
    trace = plant_fault(example(), code)
    assert FaultCode(code) in {finding.code for finding in check_trace(trace)}


def test_clean_trace_has_no_quality_findings():
    assert check_trace(example()) == []


def test_unsupported_number_is_a_low_confidence_signal():
    trace = example().model_copy(update={"answer": "It has 42 residents [a]."})
    results = check_trace(trace)
    assert results[0].code == FaultCode.GEN_HALLUC
    assert results[0].confidence == 0.5
