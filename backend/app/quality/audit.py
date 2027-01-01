import json
import time

from pydantic import ValidationError

from app.llm.gateway import Gateway, GatewayError
from app.quality.checks import check_trace, finding
from app.rag.import_hotpot import ROOT
from app.schemas.quality import JudgeResponse
from app.schemas.trace import Trace
from app.schemas.verdict import FaultCode, Verdict, VerdictMeta

QUALITY_CODES = {FaultCode.GEN_HALLUC, FaultCode.GEN_CITATION, FaultCode.GEN_OVERCONF}
VERSION = "v2"


def audit(trace: Trace, gateway: Gateway) -> Verdict:
    start = time.perf_counter()
    findings = check_trace(trace)
    calls = 0
    trace_id = trace.trace_id or "unidentified"
    prompt = (ROOT / "prompts" / VERSION / "quality_judge.txt").read_text(encoding="utf-8")
    context = (trace.stages or {}).get("context")
    ids = context.chunk_ids or [] if context else []
    payload = {"query": trace.query, "answer": trace.answer, "context_text": trace.context_text,
               "chunks": {key: trace.chunks[key].text for key in ids if key in trace.chunks}}
    prompt += "\n" + json.dumps(payload, ensure_ascii=False)
    model = None
    for attempt in range(2):
        try:
            calls += 1
            result = gateway.generate("judge", prompt, VERSION, max_output_tokens=512)
            model = result.model
            response = JudgeResponse.model_validate_json(result.text or "")
            if not set(response.findings) <= QUALITY_CODES or (response.findings and not response.evidence):
                raise ValueError("Invalid quality findings")
            break
        except (ValidationError, ValueError):
            if attempt == 0:
                prompt += "\nReturn a valid JSON object matching the requested fields."
                continue
            response = None
        except GatewayError:
            response = None
            break
    meta = VerdictMeta(models={"judge": model} if model else {}, prompt_version=VERSION,
                       calls=calls, ms=(time.perf_counter() - start) * 1000)
    if response is None:
        return Verdict(trace_id=trace_id, status="audit_error", meta=meta)
    seen = {item.code for item in findings}
    for code in response.findings:
        if code not in seen:
            findings.append(finding(code, "generation", ". ".join(response.evidence),
                                    "Review the answer against its context."))
            seen.add(code)
    if findings:
        findings[0].primary = True
    return Verdict(trace_id=trace_id, status="flagged" if findings else "clean",
                   findings=findings, metrics=response.metrics, meta=meta)
