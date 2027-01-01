import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.quality.checks import check_trace  # noqa: E402
from app.schemas.quality import DevLabel  # noqa: E402
from app.schemas.trace import Trace  # noqa: E402
from app.schemas.verdict import FaultCode  # noqa: E402


def score(traces, labels):
    by_id = {label.trace_id: label for label in labels}
    if len(by_id) != len(labels) or len({t.trace_id for t in traces}) != len(traces):
        raise ValueError("Duplicate trace or label IDs")
    if {t.trace_id for t in traces} != set(by_id):
        raise ValueError("Trace and label IDs do not match")
    counts = {code: Counter() for code in FaultCode if code != FaultCode.NONE}
    for trace in traces:
        expected = set(by_id[trace.trace_id].codes) - {FaultCode.NONE}
        predicted = {finding.code for finding in check_trace(trace)}
        for code, count in counts.items():
            count["tp" if code in expected and code in predicted else
                  "fn" if code in expected else "fp" if code in predicted else "tn"] += 1
    return {code.value: {**{key: count[key] for key in ("tp", "fp", "fn", "tn")},
                         "support": count["tp"] + count["fn"],
                         "precision": count["tp"] / (count["tp"] + count["fp"])
                         if count["tp"] + count["fp"] else None,
                         "recall": count["tp"] / (count["tp"] + count["fn"])
                         if count["tp"] + count["fn"] else None}
            for code, count in counts.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev"], required=True)
    parser.parse_args()
    directory = ROOT / "data/dev"
    traces = [Trace.model_validate_json(line) for line in
              (directory / "traces.jsonl").read_text(encoding="utf-8").splitlines()]
    labels = [DevLabel.model_validate_json(line) for line in
              (directory / "labels.jsonl").read_text(encoding="utf-8").splitlines()]
    report = {"split": "dev", "mode": "deterministic_quality", "traces": len(traces),
              "codes": score(traces, labels)}
    output = json.dumps(report, indent=2)
    (directory / "scorecard.json").write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
