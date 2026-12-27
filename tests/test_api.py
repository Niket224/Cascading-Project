from fastapi.testclient import TestClient

from hybrid_agent_framework.main import app

client = TestClient(app)


def test_root() -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {"service": "hybrid-agent-framework", "status": "ok"}


def test_health() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "healthy",
        "service": "hybrid-agent-framework",
    }
