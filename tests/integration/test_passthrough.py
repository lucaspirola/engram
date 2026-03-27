import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch

PAYLOAD = {"model": "local-llama",
           "messages": [{"role": "user", "content": "Hello"}],
           "stream": False}

BACKEND_RESPONSE = {"id": "c1", "object": "chat.completion",
                    "choices": [{"message": {"role": "assistant",
                                             "content": "Hi there"}}]}

def test_chat_completions_endpoint_exists():
    from loop_middleware.main import create_app
    with patch("loop_middleware.orchestrator.forward_request",
               return_value=BACKEND_RESPONSE) as mock:
        client = TestClient(create_app())
        resp = client.post("/v1/chat/completions", json=PAYLOAD)
        mock.assert_called_once()
    assert resp.status_code == 200

def test_models_endpoint_exists():
    from loop_middleware.main import create_app
    client = TestClient(create_app())
    assert client.get("/v1/models").status_code == 200

def test_invalid_payload_returns_422():
    from loop_middleware.main import create_app
    client = TestClient(create_app())
    resp = client.post("/v1/chat/completions", json={"model": "x"})
    assert resp.status_code == 422
