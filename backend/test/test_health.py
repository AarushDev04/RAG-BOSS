from fastapi.testclient import TestClient

from app.main import app
from app.schemas.health import HealthResponse


def test_health_endpoint():
    response = TestClient(app).get("/health")
    assert response.status_code == 200
    assert HealthResponse.model_validate(response.json()).status == "ok"
    assert response.json()["quota_left"] is None
