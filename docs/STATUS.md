# M0 status

## Exit gate

**Reported passed.** The user reports green CI and Deploy Pages on commit 1421e71, a live Pages site and a 200 response for Render /health. Local HEAD is 1421e71. Remote runs and Render logs were not independently checked. Some M0 checklist items remain partially verified.

## Checklist

| Step | State | Evidence |
| --- | --- | --- |
| Create GitHub, AI Studio, Groq and Render accounts | Partly done | GitHub and Render usage reported by user. AI Studio and Groq account state not independently verified. |
| Create public repository and section 3 layout | Partly done | Git root is this project; AGENTS.md and docs/SPEC.md exist. Section 3 directories and future modules are not all populated. Public visibility not independently verified. |
| Create private holdout store | Done | User reports created. Store and labels were not accessed. |
| Confirm model IDs and actual quotas | Partly done | User supplied limits dated 1 Jan 2027. Google documentation lists gemini-3.5-flash-lite, gemini-3.1-flash-lite and gemini-embedding-2. Account-specific availability via list-models API remains unverified. |
| Add CI for lint, tests and secret scan | Partly done | .github/workflows/ci.yml contains lint and tests. User reports CI green on 1421e71. Secret scan remains omitted. |
| Deploy Render health and Pages placeholder | Done | User reports /health returns 200 in Render logs, Python 3.13.5 on Render and live https://aarushdev04.github.io/RAG-BOSS/. .github/workflows/pages.yml and backend/app/main.py exist. Deployment evidence is user-reported. |

## Local verification

From project root, git rev-parse --short HEAD

```text
1421e71
```

From project root, backend/.venv/Scripts/ruff.exe check .

```text
All checks passed!
```

From backend, .venv/Scripts/pytest.exe -q

```text
1 passed, 1 warning in 0.75s
```

The warning is a Starlette/AnyIO deprecation. Local python --version returned Python 3.11.9. CI specifies 3.13 and Render reportedly uses 3.13.5.

## Untested and simulated

- Remote CI and deployment results are user-reported. No independent Render health request was made.
- Account-specific model availability and quotas were not checked through provider APIs. The limits supplied by the user remain unverified.
- The health endpoint is a liveness placeholder. quota_left is null and no quota tracking is implemented.
- Only the health test ran locally. No model responses were used or simulated in this audit. The frontend was not built locally.
- No secret scan was run. No holdout content was accessed.

## Documentation checked

Google lists the Gemini IDs in https://ai.google.dev/gemini-api/docs/models and https://ai.google.dev/gemini-api/docs/embeddings. This is documentation confirmation, not a live list-models response.

## Next step

Review the partially verified M0 checklist items before starting M1. No M1 implementation or configuration changes were made in this audit.

## M1 part 1

**Implemented for the general gateway and schemas.** Trace and verdict contracts, tests, provider adapters, persistent cache, rolling request/token accounting, pacing, retries, chat fallback and metadata logging are present. Embeddings use one configured model with no fallback.

Local verification from backend:

```text
pytest -q
11 passed, 1 warning in 1.10s
ruff check ..
All checks passed!
```

The warning is the Starlette/AnyIO deprecation. Four live verification calls succeeded through the gateway for gemini-3.5-flash-lite, gemini-3.1-flash-lite, openai/gpt-oss-120b and gemini-embedding-2. Retries and fallback were disabled for those calls. No credentials or response content were printed.

## Remaining and limitations

- Prompt Guard-specific integration is outside the agreed scope and is not configured or verified.
- Ollama was tested with a fake HTTP response only. Set OLLAMA_MODEL for local use.
- Rate accounting is local to the shared SQLite file. Other clients using the same provider account are not counted. Token reservations use caller counts or a byte-based estimate plus overhead, then reconcile reported usage.
- Provider limits and live availability may differ by account. Only the four calls above were verified.
- The demo RAG and later M1 work have not started.

## M1 demo RAG

**Local exit gate passed.** A live HotpotQA training question produced a full trace with two citations. The vector, BM25, graph, fusion, deterministic reranking, context and generation stages are recorded. Replay and corpus search endpoints are covered by tests.

- Corpus: 240 paragraphs and 240 chunks from the HotpotQA distractor training split. Attribution and CC BY-SA 4.0 terms are in `data/corpus/README.md`.
- Precomputed 240 vectors of dimension 3,072 through 15 Gemini batch requests, with retries disabled. The manifest records the model and corpus hash.
- The graph uses title mentions in passages as directed edges. The measured corpus graph has 88 edges.
- The live end-to-end check used one query embedding and one generation call, with retries and fallback disabled. Generation used `gemini-3.5-flash-lite`.

### Verification

From `backend`, `python -m app.rag.measure_memory` returned

```json
{
  "platform": "Windows",
  "python": "3.11.9",
  "chunks": 240,
  "dimensions": 3072,
  "graph_edges": 88,
  "demo_requests": 1,
  "provider": "offline fake",
  "peak_mib": 79.65,
  "budget_mib": 512,
  "within_budget": true
}
```

The measurement covers one process loading the real index and handling one demo request with an offline provider stub. It does not measure Render, concurrent requests or live provider overhead.

```text
pytest -q
16 passed, 1 warning in 2.44s
ruff check ..
All checks passed!
```

The warning is the existing Starlette/AnyIO deprecation. Dependencies are pinned in `backend/requirements.txt`. NumPy handles vector operations, rank-bm25 supplies lexical ranking, and NetworkX stores the mention graph.

### Remaining

- Render memory and concurrent load are unmeasured. The local result does not establish a hosted peak.
- The demo and replay endpoints require the corpus and prompt files shipped alongside `backend`. Verify those assets are included in the deployment.
- No M2 detector work has started.

## M1 corpus expansion and exit gate

**Passed locally.** The M1 exit gate requires a full trace from a real question. [The live trace](m1-live-trace.json) contains router, vector, BM25, graph, fusion, rerank, context and generation stages, with two valid citations. It used one query embedding and one generation call, with retries and fallback disabled.

### Done

- Expanded the HotpotQA distractor training corpus to 700 distinct paragraphs and 700 chunks. The 231 included questions retain all supporting-title chunks.
- Reused the original 240 vectors and embedded 460 new inputs through the gateway. The checkpoint allowed the run to resume at 608 vectors. All 240 original vectors were verified identical afterward.
- Raised the precompute limit to 10,000 chunks and added atomic checkpoints, input/model validation and token-budget-aware batching.
- Verified all supporting chunk IDs exist and the saved trace validates against the trace schema.

### Local verification

```text
pytest -q
20 passed, 1 warning in 14.32s
ruff check ..
All checks passed!
```

```json
{
  "platform": "Windows",
  "python": "3.11.9",
  "chunks": 700,
  "dimensions": 3072,
  "graph_edges": 248,
  "demo_requests": 1,
  "provider": "offline fake",
  "peak_mib": 94.98,
  "budget_mib": 512,
  "within_budget": true
}
```

### Not done and known problems

- The existing Starlette/AnyIO deprecation warning remains.
- Memory was measured locally for one request with a fake provider. Hosted memory, concurrency and deployment of the expanded assets remain unverified.
- M2 has not started. No holdout data was accessed.

### Next step

Review the M1 evidence and begin M2 only when requested.

## M2 quality work

**In progress.** M1 was fast-forwarded into `main` and pushed at `31dc09f`. M2 work is on `m2-detectors`. The corpus count was confirmed as 700 chunks before branching.

### Done

- Added demo fault switches for VEC_FAIL, BM25_FAIL, GRAPH_FAIL, FUSION_DROP, RERANK_DROP, CTX_TRUNC and ORCH_ROUTE.
- Generated 60 labelled dev traces, including 8 clean traces, using the real retrieval pipeline with an offline lexical embedding proxy and extractive answers. No live model calls were made.
- Added deterministic channel, empty-stage, context, route, citation and numerical consistency checks. Numerical mismatch is a low-confidence heuristic.
- Added a schema-validated quality judge with one JSON retry and an `audit_error` failure path. The quality judge uses the v2 prompt and gateway.
- Ran `python -m evaluator.run --split dev`. The [scorecard](../data/dev/scorecard.json) contains per-code counts and metrics.

### Measured results

| Code | Support | TP | FP | FN | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| VEC_FAIL | 8 | 8 | 0 | 0 | 1.00 | 1.00 |
| BM25_FAIL | 8 | 8 | 0 | 0 | 1.00 | 1.00 |
| GRAPH_FAIL | 8 | 8 | 0 | 0 | 1.00 | 1.00 |
| FUSION_DROP | 7 | 7 | 0 | 0 | 1.00 | 1.00 |
| RERANK_DROP | 7 | 7 | 0 | 0 | 1.00 | 1.00 |
| CTX_TRUNC | 7 | 7 | 0 | 0 | 1.00 | 1.00 |
| ORCH_ROUTE | 7 | 7 | 0 | 0 | 1.00 | 1.00 |

These scores cover conspicuous synthetic switches only. All other codes have zero positive examples and undefined recall. Precision is undefined where there are no predictions. Live judge accuracy and naturally occurring faults remain unmeasured.

### Verification

```text
pytest -q
31 passed, 1 warning in 7.86s
ruff check ..
All checks passed!
```

The warning is the existing Starlette/AnyIO deprecation.

### Not done and next step

Prompt-injection detection and security-policy enforcement remain unimplemented. M2's full exit gate is therefore pending. The combined quality judge was tested with fake responses only. Review the quality results and remaining scope before declaring M2 complete. No holdout data was accessed.
