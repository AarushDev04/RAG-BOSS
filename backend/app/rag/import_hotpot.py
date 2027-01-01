"""Import a bounded sample from the public HotpotQA distractor training split."""

import argparse
import hashlib
import json
import textwrap
import urllib.parse
import urllib.request
from collections.abc import Iterable, Iterator
from pathlib import Path

from app.schemas.rag import CorpusChunk

ROOT = Path(__file__).resolve().parents[3]
ROWS_URL = "https://datasets-server.huggingface.co/rows"


def chunk_sentences(sentences: list[str], max_chars: int = 1800) -> list[str]:
    if max_chars < 1:
        raise ValueError("max_chars must be positive")
    pieces = [
        piece for sentence in sentences
        for piece in textwrap.wrap(" ".join(sentence.split()), width=max_chars)
    ]
    chunks: list[str] = []
    current = ""
    for piece in pieces:
        if current and len(current) + 1 + len(piece) > max_chars:
            chunks.append(current)
            current = ""
        current = f"{current} {piece}".strip()
    if current:
        chunks.append(current)
    return chunks


def select_chunks(paragraphs: dict[str, list[str]], limit: int) -> list[CorpusChunk]:
    result = []
    for title, sentences in paragraphs.items():
        doc_id = hashlib.sha256(title.encode()).hexdigest()[:16]
        url_title = urllib.parse.quote(title.replace(" ", "_"), safe="()")
        for i, text in enumerate(chunk_sentences(sentences)):
            chunk_id = hashlib.sha256(f"{doc_id}:{i}:{text}".encode()).hexdigest()[:20]
            result.append(CorpusChunk(chunk_id=chunk_id, doc_id=doc_id, title=title,
                                      text=text, source_url=f"https://en.wikipedia.org/wiki/{url_title}"))
            if len(result) >= limit:
                return result
    return result


def fetch_paragraphs(target: int) -> dict[str, list[str]]:
    paragraphs: dict[str, list[str]] = {}
    for offset in range(0, 2000, 20):
        params = urllib.parse.urlencode({
            "dataset": "hotpotqa/hotpot_qa", "config": "distractor",
            "split": "train", "offset": offset, "length": 20,
        })
        with urllib.request.urlopen(f"{ROWS_URL}?{params}", timeout=60) as response:
            rows = json.load(response)["rows"]
        for row in rows:
            context = row["row"]["context"]
            for title, sentences in zip(context["title"], context["sentences"], strict=True):
                if title and sentences:
                    paragraphs.setdefault(title, sentences)
                if len(paragraphs) >= target:
                    return paragraphs
    raise RuntimeError("Could not collect the requested number of paragraphs")


def training_rows() -> Iterator[dict]:
    for offset in range(0, 20000, 20):
        params = urllib.parse.urlencode({
            "dataset": "hotpotqa/hotpot_qa", "config": "distractor",
            "split": "train", "offset": offset, "length": 20,
        })
        with urllib.request.urlopen(f"{ROWS_URL}?{params}", timeout=60) as response:
            rows = json.load(response)["rows"]
        if not rows:
            return
        for row in rows:
            yield row["row"]


def select_supported_rows(
    rows: Iterable[dict], existing: list[CorpusChunk], target: int,
) -> tuple[list[CorpusChunk], list[dict]]:
    by_title: dict[str, list[CorpusChunk]] = {}
    for chunk in existing:
        by_title.setdefault(chunk.title, []).append(chunk)
    added = []
    questions = []
    for row in rows:
        if len(by_title) >= target:
            break
        context = row["context"]
        paragraphs = dict(zip(context["title"], context["sentences"], strict=True))
        titles = list(dict.fromkeys(row["supporting_facts"]["title"]))
        if not titles or any(not paragraphs.get(title) for title in titles):
            continue
        new_titles = {title: paragraphs[title] for title in titles if title not in by_title}
        if not new_titles:
            continue
        for chunk in select_chunks(new_titles, 100000):
            by_title.setdefault(chunk.title, []).append(chunk)
            added.append(chunk)
        question_id = row.get("id") or row.get("_id") or hashlib.sha256(
            row["question"].encode()
        ).hexdigest()
        questions.append({"id": question_id, "question": row["question"],
                          "support_chunk_ids": [chunk.chunk_id for title in titles
                                                for chunk in by_title[title]]})
    return added, questions


def expand_corpus(target: int) -> None:
    from app.rag.precompute import read_chunks

    corpus = ROOT / "data/corpus"
    path = corpus / "chunks.jsonl"
    existing = read_chunks(path)
    added, questions = select_supported_rows(training_rows(), existing, target)
    if len({c.title for c in existing + added}) < target:
        raise RuntimeError("Could not collect the requested supported paragraphs")
    # Preserve the exact original bytes for embedding manifest verification.
    with path.open("ab") as handle:
        for chunk in added:
            handle.write((chunk.model_dump_json() + "\n").encode())
    (corpus / "hotpot_questions.jsonl").write_text(
        "".join(json.dumps(q, ensure_ascii=False) + "\n" for q in questions), encoding="utf-8",
    )
    print(f"Added {len(added)} chunks; retained {len(questions)} complete questions")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--paragraphs", type=int, default=240)
    parser.add_argument("--chunks", type=int, default=256)
    parser.add_argument("--output", type=Path, default=ROOT / "data/corpus/chunks.jsonl")
    parser.add_argument("--expand-supported", type=int)
    args = parser.parse_args()
    if args.expand_supported is not None:
        if args.expand_supported < 1:
            parser.error("Target must be positive")
        expand_corpus(args.expand_supported)
        return
    if args.paragraphs < 1 or args.chunks < 1:
        parser.error("Counts must be positive")
    chunks = select_chunks(fetch_paragraphs(args.paragraphs), args.chunks)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(c.model_dump_json() + "\n" for c in chunks), encoding="utf-8")
    print(f"Wrote {len(chunks)} chunks from {len({c.doc_id for c in chunks})} paragraphs")


if __name__ == "__main__":
    main()
