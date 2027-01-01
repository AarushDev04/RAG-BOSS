# M0 status

## Gate

**Not passed.** The local backend test and lint pass through the virtual environment. Render and GitHub Pages deployments and remote CI have not been verified.

## Steps

| M0 step | State | Evidence |
| --- | --- | --- |
| Create GitHub, AI Studio, Groq and Render accounts | Not done | Account state unverified |
| Public repo and section 3 layout | Partly done | Local layout, AGENTS.md, docs/SPEC.md; Git root resolves to C:/Users/KIIT0001 rather than this directory |
| Private holdout store | Not done | No store accessed or created |
| Confirm model IDs and quotas | Not done | No provider account or quota verification |
| CI lint, tests and secret scan | Partly done | .github/workflows/ci.yml contains lint and tests; secret scan omitted |
| Render health and Pages placeholder | Partly done | backend/app/main.py and frontend/src/main.jsx exist; no deployment verified |

## Local verification

`backend/.venv/Scripts/python.exe -m pytest -q` from backend

```text
1 passed, 1 warning in 0.66s
```

`backend/.venv/Scripts/ruff.exe check ..` from backend

```text
All checks passed!
```

The direct `pytest -q` executable failed with `ModuleNotFoundError: No module named 'app'`. The module invocation passed. The warning is an AnyIO deprecation in Starlette.

DOCX conversion comparison found 9 of 9 tables and 5 of 5 code blocks, with zero missing table cell texts or code block texts.

## Not done and known problems

- Frontend build and development server untested. npm is unavailable in the current environment, and frontend/package-lock.json is absent. CI uses npm ci and will need a lockfile.
- CI is untested on GitHub. Secret scanning was omitted.
- No Render service or Pages site verified. No Pages deployment workflow exists.
- Section 3 directories without files are not retained by Git.
- No live model calls or quota checks performed. Health reports quota_left as null until quota tracking exists.
- Dependencies are pinned in backend/requirements.txt and frontend/package.json. FastAPI, Uvicorn and Pydantic support the API, httpx supports HTTP testing, pytest and Ruff support verification, and React/Vite provide the placeholder UI and build.

## Next step

Resolve M0 gaps and verify the remote gate before starting M1.
