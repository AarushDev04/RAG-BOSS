from fastapi import FastAPI

from app.schemas.health import HealthResponse

app = FastAPI(title="RAG BOSS")


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok")
