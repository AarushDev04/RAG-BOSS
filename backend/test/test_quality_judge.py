from app.llm.gateway import Result
from app.quality.audit import audit
from test_quality import example


class Judge:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = 0

    def generate(self, *args, **kwargs):
        self.calls += 1
        return Result(model="fixture", provider="fake", text=next(self.responses))


def test_judge_retries_invalid_json_then_returns_verdict():
    judge = Judge(["invalid", '{"metrics":{"groundedness":0.9,"context_relevance":0.8,'
                              '"answer_relevance":0.9},"findings":[],"evidence":[]}'])
    result = audit(example(), judge)
    assert result.status == "clean"
    assert judge.calls == 2


def test_judge_failure_is_audit_error():
    result = audit(example(), Judge(["invalid", "invalid"]))
    assert result.status == "audit_error"
