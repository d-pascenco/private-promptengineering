import sys
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.backend import BackendError
from app.main import create_app
from app.settings import Settings


class FakeBackend:
    def __init__(self, error=None):
        self.error = error
        self.calls = []

    def ask(self, prompt, system=None, n_predict=None, temperature=None):
        self.calls.append(
            {
                "prompt": prompt,
                "system": system,
                "n_predict": n_predict,
                "temperature": temperature,
            }
        )
        if self.error:
            raise BackendError(self.error)
        return {
            "answer": f"echo: {prompt}",
            "prompt_tokens": 3,
            "output_tokens": 2,
        }


def make_client(backend=None):
    settings = Settings(
        service_version="test-1",
        model_version="fake-model",
        mode="cipher",
    )
    return TestClient(create_app(backend=backend, settings=settings))


def test_health_and_version():
    client = make_client(FakeBackend())
    assert client.get("/health").json() == {"status": "ok"}
    version = client.get("/version").json()
    assert version == {
        "version": "test-1",
        "model_version": "fake-model",
        "mode": "cipher",
    }


def test_ask_returns_answer_and_request_id():
    backend = FakeBackend()
    client = make_client(backend)
    resp = client.post(
        "/ask",
        json={"prompt": "привет", "system": "ты ассистент", "n_predict": 32},
        headers={"X-Request-ID": "req-123"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["request_id"] == "req-123"
    assert body["answer"] == "echo: привет"
    assert body["model_version"] == "fake-model"
    assert body["prompt_tokens"] == 3
    assert body["output_tokens"] == 2
    assert backend.calls[0]["system"] == "ты ассистент"
    assert backend.calls[0]["n_predict"] == 32


def test_empty_prompt_does_not_call_model():
    backend = FakeBackend()
    client = make_client(backend)
    assert client.post("/ask", json={"prompt": ""}).status_code == 422
    assert client.post("/ask", json={"prompt": "   "}).status_code == 422
    assert backend.calls == []


def test_invalid_limits_rejected():
    backend = FakeBackend()
    client = make_client(backend)
    assert client.post(
        "/ask", json={"prompt": "x", "n_predict": 0}
    ).status_code == 422
    assert client.post(
        "/ask", json={"prompt": "x", "temperature": 5}
    ).status_code == 422
    assert backend.calls == []


def test_backend_error_is_controlled():
    client = make_client(FakeBackend(error="HTTP 500: boom"))
    resp = client.post("/ask", json={"prompt": "x"})
    assert resp.status_code == 502
    detail = resp.json()["detail"]
    assert detail["error"] == "ошибка модели"
    assert detail["request_id"]


def test_backend_timeout_is_504():
    client = make_client(FakeBackend(error="timed out"))
    resp = client.post("/ask", json={"prompt": "x"})
    assert resp.status_code == 504
    assert resp.json()["detail"]["error"] == "ошибка модели"
