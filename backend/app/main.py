from fastapi import FastAPI

from app.api.rag import router as rag_router
from app.schemas.health import HealthResponse

app = FastAPI(title="RAG BOSS")
app.include_router(rag_router)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok")
