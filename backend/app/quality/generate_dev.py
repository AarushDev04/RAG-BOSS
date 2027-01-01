"""Generate offline, labelled development traces using the demo retrieval pipeline."""

import json
import re

from app.llm.gateway import Result
from app.rag.hybrid import HybridRAG
from app.rag.import_hotpot import ROOT
from app.rag.precompute import CORPUS
from app.schemas.quality import DevLabel
from app.schemas.verdict import FaultCode

FAULTS = [None, "VEC_FAIL", "BM25_FAIL", "GRAPH_FAIL", "FUSION_DROP", "RERANK_DROP",
          "CTX_TRUNC", "ORCH_ROUTE"]


class OfflineGateway:
    """Deterministic development stand-in. No model calls are made."""

    def __init__(self, rag):
        self.rag = rag
        self.positions = {chunk.chunk_id: i for i, chunk in enumerate(rag.chunks)}

    def embed(self, query):
        hits = self.rag._lexical(query, 5)
        positions = [self.positions[hit.chunk_id] for hit in hits]
        vector = self.rag.vectors[positions].mean(axis=0) if positions else self.rag.vectors[0]
        return Result(model="offline-lexical-proxy", provider="fake", vector=vector.tolist())

    def generate(self, role, prompt, version, **kwargs):
        payload = json.loads(prompt.rsplit("\n", 1)[1])
        passage = payload["passages"][0]
        sentence = re.split(r"(?<=[.!?])\s+", passage["text"], maxsplit=1)[0]
        return Result(model="offline-extractive", provider="fake",
                      text=f"{sentence} [{passage['id']}]")


def main():
    rag = HybridRAG.from_disk()
    rag.gateway = OfflineGateway(rag)
    with (CORPUS / "hotpot_questions.jsonl").open(encoding="utf-8") as handle:
        questions = [json.loads(line)["question"] for line in handle if line.strip()][:60]
    if len(questions) != 60:
        raise ValueError("Expected at least 60 training questions")
    directory = ROOT / "data/dev"
    directory.mkdir(parents=True, exist_ok=True)
    traces, labels = [], []
    for index, query in enumerate(questions):
        fault = FAULTS[index % len(FAULTS)]
        trace = rag.run(query, fault)
        trace.trace_id = f"dev-{index + 1:03d}"
        traces.append(trace.model_dump_json())
        labels.append(DevLabel(trace_id=trace.trace_id, codes=[FaultCode(fault)] if fault else
                               [FaultCode.NONE]).model_dump_json())
    (directory / "traces.jsonl").write_text("\n".join(traces) + "\n", encoding="utf-8")
    (directory / "labels.jsonl").write_text("\n".join(labels) + "\n", encoding="utf-8")
    print(f"Generated {len(traces)} offline dev traces")


if __name__ == "__main__":
    main()
