import pytest
from pydantic import ValidationError

from app.schemas.trace import Trace
from app.schemas.verdict import Verdict


def test_trace_example_and_partial_stages():
    trace = Trace.model_validate({
        "trace_id": "example",
        "query": "What is here?",
        "answer": "A book [c1]",
        "stages": {"context": {"chunk_ids": ["c1"], "truncated": False}},
        "chunks": {"c1": {"doc_id": "d1", "text": "A book", "doc_version": "1"}},
        "citations": ["c1"],
    })
    assert trace.chunks["c1"].text == "A book"
    assert Trace(query="Q", answer="A", context_text="Context").stages is None


def test_trace_requires_context_and_answer():
    with pytest.raises(ValidationError):
        Trace(query="Q", answer="A")
    with pytest.raises(ValidationError):
        Trace(query="Q", context_text="C")


def test_verdict_validates_evidence_and_confidence():
    data = {
        "trace_id": "example",
        "status": "flagged",
        "findings": [{
            "code": "GRAPH_FAIL", "primary": True, "severity": "high", "confidence": 0.9,
            "evidence": [{"stage": "graph", "detail": "timeout"}],
            "ruled_out": [{"code": "SRC_MISSING", "why": "fact present"}],
            "explanation": "Channel timed out", "suggested_fix": "Retry channel",
        }],
        "metrics": {"context_relevance": 0.4, "groundedness": 0.5, "answer_relevance": 0.8},
        "meta": {"models": {}, "prompt_version": "v1", "calls": 2, "ms": 0},
    }
    assert Verdict.model_validate(data).findings[0].confidence == 0.9
    data["findings"][0]["confidence"] = 1.1
    with pytest.raises(ValidationError):
        Verdict.model_validate(data)


def test_audit_error_is_distinct_from_clean():
    result = Verdict(trace_id="example", status="audit_error")
    assert result.status == "audit_error"


def test_verdict_requires_a_primary_finding_for_flags():
    with pytest.raises(ValidationError):
        Verdict(trace_id="example", status="flagged")
    finding = {
        "code": "GRAPH_FAIL", "primary": False, "severity": "high", "confidence": 0.5,
        "evidence": [], "explanation": "Example", "suggested_fix": "Review",
    }
    with pytest.raises(ValidationError):
        Verdict(trace_id="example", status="flagged", findings=[finding])
    finding["primary"] = True
    assert Verdict(trace_id="example", status="flagged", findings=[finding]).findings
    with pytest.raises(ValidationError):
        Verdict(trace_id="example", status="clean", findings=[finding])
