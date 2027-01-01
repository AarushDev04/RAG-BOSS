import numpy as np
import pytest

from app.rag.precompute import Checkpoint, prepare_vectors
from app.schemas.rag import CorpusChunk
from app.rag.import_hotpot import select_supported_rows


def chunks():
    return [CorpusChunk(chunk_id=str(i), doc_id=str(i), title=f"Title {i}",
                        text=f"Text {i}", source_url="https://example.org") for i in range(4)]


class BatchGateway:
    def __init__(self, fail=False):
        self.calls = []
        self.fail = fail

    def embed_batch(self, texts):
        from app.llm.gateway import Result

        self.calls.append(texts)
        if self.fail and len(self.calls) == 2:
            raise RuntimeError("interrupted")
        return [Result(model="fixture", provider="fake", vector=[1., 2.]) for _ in texts]


def test_checkpoint_resumes_after_failure(tmp_path):
    gateway = BatchGateway(fail=True)
    path = tmp_path / "checkpoint.npz"
    with pytest.raises(RuntimeError, match="interrupted"):
        prepare_vectors(chunks(), gateway, "fixture", path, batch_size=1,
                        existing=[("0", np.array([3., 4.]))])
    resumed = BatchGateway()
    matrix = prepare_vectors(chunks(), resumed, "fixture", path, batch_size=1,
                             existing=[("0", np.array([3., 4.]))])
    assert len(resumed.calls) == 2
    assert matrix.shape == (4, 2)
    np.testing.assert_array_equal(matrix[0], [3., 4.])


def test_checkpoint_rejects_changed_inputs(tmp_path):
    path = tmp_path / "checkpoint.npz"
    prepare_vectors(chunks(), BatchGateway(), "fixture", path, batch_size=2)
    changed = chunks()
    changed[0].text = "changed"
    with pytest.raises(ValueError, match="checkpoint"):
        prepare_vectors(changed, BatchGateway(), "fixture", path)
    with pytest.raises(ValueError, match="checkpoint"):
        prepare_vectors(chunks(), BatchGateway(), "other", path)


def test_checkpoint_schema_rejects_duplicate_ids():
    with pytest.raises(ValueError):
        Checkpoint(model="fixture", fingerprint="abc", chunk_ids=["a", "a"])


def test_supported_rows_keep_all_support_and_skip_incomplete():
    rows = [
        {"_id": "bad", "question": "Missing?", "context": {"title": ["A"], "sentences": [["A."]]},
         "supporting_facts": {"title": ["A", "B"], "sent_id": [0, 0]}},
        {"_id": "good", "question": "Both?", "context": {"title": ["A", "B"],
         "sentences": [["A."], ["B."]]}, "supporting_facts": {"title": ["A", "B"],
         "sent_id": [0, 0]}},
    ]
    added, questions = select_supported_rows(rows, [], target=2)
    assert {c.title for c in added} == {"A", "B"}
    assert len(questions) == 1
    assert set(questions[0]["support_chunk_ids"]) == {c.chunk_id for c in added}
