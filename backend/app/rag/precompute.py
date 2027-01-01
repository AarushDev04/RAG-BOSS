"""Precompute embeddings through the gateway. Each batch is sent once."""

import hashlib
import json
from pathlib import Path

import numpy as np

from app.llm.gateway import Gateway
from app.rag.import_hotpot import ROOT
from app.schemas.rag import CorpusChunk

CORPUS = ROOT / "data" / "corpus"


def read_chunks(path: Path = CORPUS / "chunks.jsonl") -> list[CorpusChunk]:
    with path.open(encoding="utf-8") as handle:
        return [CorpusChunk.model_validate_json(line) for line in handle if line.strip()]


def embedding_text(chunk: CorpusChunk) -> str:
    return f"{chunk.title}\n{chunk.text}"


def corpus_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def main() -> None:
    chunks = read_chunks()
    if not 0 < len(chunks) <= 256:
        raise ValueError("Precompute is limited to 256 chunks")
    gateway = Gateway.from_config()
    vectors = []
    for start in range(0, len(chunks), 16):
        batch = chunks[start:start + 16]
        results = gateway.embed_batch([embedding_text(chunk) for chunk in batch])
        vectors.extend(result.vector for result in results)
        print(f"Embedded {len(vectors)}/{len(chunks)}", flush=True)
    matrix = np.asarray(vectors, dtype=np.float32)
    if matrix.ndim != 2 or not np.isfinite(matrix).all():
        raise ValueError("Invalid embedding matrix")
    np.save(CORPUS / "embeddings.npy", matrix, allow_pickle=False)
    manifest = {
        "model": gateway.config.models["embedding"].model,
        "shape": list(matrix.shape),
        "corpus_sha256": corpus_hash(CORPUS / "chunks.jsonl"),
        "dtype": "float32",
    }
    (CORPUS / "embeddings.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {matrix.shape[0]} vectors of dimension {matrix.shape[1]}")


if __name__ == "__main__":
    main()
