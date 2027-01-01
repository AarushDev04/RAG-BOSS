"""Precompute embeddings through the gateway. Each batch is sent once."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np

from app.llm.gateway import Gateway
from app.rag.import_hotpot import ROOT
from app.schemas.rag import Checkpoint, CorpusChunk

CORPUS = ROOT / "data" / "corpus"


def read_chunks(path: Path = CORPUS / "chunks.jsonl") -> list[CorpusChunk]:
    with path.open(encoding="utf-8") as handle:
        return [CorpusChunk.model_validate_json(line) for line in handle if line.strip()]


def embedding_text(chunk: CorpusChunk) -> str:
    return f"{chunk.title}\n{chunk.text}"


def corpus_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def fingerprint(chunks: list[CorpusChunk]) -> str:
    data = [chunk.model_dump() for chunk in chunks]
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def save_checkpoint(path: Path, metadata: Checkpoint, vectors: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as handle:
        np.savez(handle, metadata=metadata.model_dump_json(), vectors=vectors)
    os.replace(temporary, path)


def prepare_vectors(
    chunks: list[CorpusChunk], gateway: Gateway, model: str, path: Path, *,
    batch_size: int = 16, existing: list[tuple[str, np.ndarray]] | None = None,
    token_budget: int | None = None, token_overhead: int = 0,
) -> np.ndarray:
    ids = [chunk.chunk_id for chunk in chunks]
    digest = fingerprint(chunks)
    Checkpoint(model=model, fingerprint=digest, chunk_ids=ids)
    if not chunks or len(chunks) > 10000 or batch_size < 1:
        raise ValueError("Expected 1 to 10000 chunks and a positive batch size")
    vectors = dict(existing or [])
    if not set(vectors).issubset(ids):
        raise ValueError("Existing vectors contain unknown chunks")
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            metadata = Checkpoint.model_validate_json(str(saved["metadata"].item()))
            matrix = saved["vectors"]
        if (metadata.model != model or metadata.fingerprint != digest
                or not set(metadata.chunk_ids).issubset(ids)
                or (matrix.ndim != 2 and not (not metadata.chunk_ids and matrix.size == 0))
                or len(matrix) != len(metadata.chunk_ids)):
            raise ValueError("Incompatible checkpoint")
        vectors.update(zip(metadata.chunk_ids, matrix, strict=True))
    if any(np.asarray(v).ndim != 1 or not np.isfinite(v).all() for v in vectors.values()):
        raise ValueError("Invalid existing vector")
    dimensions = {len(v) for v in vectors.values()}
    if len(dimensions) > 1 or 0 in dimensions:
        raise ValueError("Inconsistent vector dimensions")

    def checkpoint() -> None:
        keys = [key for key in ids if key in vectors]
        matrix = np.asarray([vectors[key] for key in keys], dtype=np.float32)
        save_checkpoint(path, Checkpoint(model=model, fingerprint=digest, chunk_ids=keys), matrix)

    pending = [chunk for chunk in chunks if chunk.chunk_id not in vectors]
    checkpoint()
    while pending:
        batch = []
        budget = 0
        for chunk in pending[:batch_size]:
            cost = len(embedding_text(chunk).encode()) + token_overhead
            if token_budget is not None and budget + cost > token_budget:
                break
            batch.append(chunk)
            budget += cost
        if not batch:
            raise ValueError("One embedding exceeds the configured token budget")
        results = gateway.embed_batch([embedding_text(chunk) for chunk in batch])
        if len(results) != len(batch):
            raise ValueError("Embedding batch size mismatch")
        for chunk, result in zip(batch, results, strict=True):
            vector = np.asarray(result.vector, dtype=np.float32)
            if (result.model != model or vector.ndim != 1 or not vector.size
                    or not np.isfinite(vector).all() or dimensions and len(vector) not in dimensions):
                raise ValueError("Invalid embedding result")
            dimensions.add(len(vector))
            vectors[chunk.chunk_id] = vector
        checkpoint()
        pending = pending[len(batch):]
        print(f"Embedded {len(vectors)}/{len(chunks)}", flush=True)
    return np.asarray([vectors[key] for key in ids], dtype=np.float32)


def main() -> None:
    chunks = read_chunks()
    gateway = Gateway.from_config()
    model = gateway.config.models["embedding"].model
    manifest_path = CORPUS / "embeddings.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    count = manifest["shape"][0]
    lines = (CORPUS / "chunks.jsonl").read_bytes().splitlines(keepends=True)
    prefix = b"".join(lines[:count]).replace(b"\r\n", b"\n")
    if (manifest["model"] != model or count > len(chunks)
            or hashlib.sha256(prefix).hexdigest() != manifest["corpus_sha256"]):
        raise ValueError("Existing embedding manifest does not match corpus prefix or model")
    old = np.load(CORPUS / "embeddings.npy", allow_pickle=False)
    if list(old.shape) != manifest["shape"]:
        raise ValueError("Existing embedding shape mismatch")
    spec = gateway.config.models["embedding"]
    from app.llm.config import BACKEND

    matrix = prepare_vectors(
        chunks, gateway, model, BACKEND / ".cache/precompute.npz",
        existing=[(chunk.chunk_id, vector) for chunk, vector in zip(chunks[:count], old, strict=True)],
        token_budget=spec.tpm, token_overhead=gateway.config.settings.token_overhead,
        batch_size=min(16, spec.rpm, spec.rpd),
    )
    temporary = CORPUS / "embeddings.tmp"
    with temporary.open("wb") as handle:
        np.save(handle, matrix, allow_pickle=False)
    os.replace(temporary, CORPUS / "embeddings.npy")
    manifest = {
        "model": model,
        "shape": list(matrix.shape),
        "corpus_sha256": corpus_hash(CORPUS / "chunks.jsonl"),
        "dtype": "float32",
    }
    temporary = CORPUS / "manifest.tmp"
    temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, manifest_path)
    print(f"Saved {matrix.shape[0]} vectors of dimension {matrix.shape[1]}")


if __name__ == "__main__":
    main()
