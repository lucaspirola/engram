import json
import pytest
from unittest.mock import patch
from fastapi.testclient import TestClient
import loop_middleware.proxy as _proxy_mod
from loop_middleware.main import create_app

SSE_CHUNKS = [
    b'data: {"id":"c1","object":"chat.completion.chunk","choices":[{"delta":{"content":"Hello"},"finish_reason":null}]}\n\n',
    b'data: {"id":"c1","object":"chat.completion.chunk","choices":[{"delta":{"content":" world"},"finish_reason":"stop"}]}\n\n',
    b'data: [DONE]\n\n',
]
BACKEND_RESPONSE = {
    "id": "c1", "object": "chat.completion",
    "choices": [{"message": {"role": "assistant", "content": "Hello world"}}],
}
STREAM_PAYLOAD = {
    "model": "local-llama",
    "messages": [{"role": "user", "content": "Hello"}],
    "stream": True,
}


async def _mock_stream(payload, settings):
    for chunk in SSE_CHUNKS:
        yield chunk


def test_stream_true_returns_text_event_stream():
    with patch("loop_middleware.orchestrator.forward_request",
               return_value=BACKEND_RESPONSE):
        with patch.object(_proxy_mod, "forward_request_stream",
                          side_effect=_mock_stream):
            client = TestClient(create_app())
            with client.stream("POST", "/v1/chat/completions",
                               json=STREAM_PAYLOAD) as resp:
                assert resp.status_code == 200
                assert "text/event-stream" in resp.headers.get("content-type", "")


def test_sse_chunks_are_valid_openai_format():
    with patch("loop_middleware.orchestrator.forward_request",
               return_value=BACKEND_RESPONSE):
        with patch.object(_proxy_mod, "forward_request_stream",
                          side_effect=_mock_stream):
            client = TestClient(create_app())
            with client.stream("POST", "/v1/chat/completions",
                               json=STREAM_PAYLOAD) as resp:
                raw = resp.read().decode()
    events = [e for e in raw.split("\n\n") if e.strip()]
    data_events = [e for e in events if e.startswith("data: ") and "DONE" not in e]
    assert len(data_events) >= 1
    for ev in data_events:
        chunk = json.loads(ev[6:])
        assert "choices" in chunk


def test_done_terminator_present():
    with patch("loop_middleware.orchestrator.forward_request",
               return_value=BACKEND_RESPONSE):
        with patch.object(_proxy_mod, "forward_request_stream",
                          side_effect=_mock_stream):
            client = TestClient(create_app())
            with client.stream("POST", "/v1/chat/completions",
                               json=STREAM_PAYLOAD) as resp:
                raw = resp.read().decode()
    assert "data: [DONE]" in raw


def test_orchestration_applies_with_streaming():
    """Body detection still runs with stream=True; large file goes to REPL."""
    big = "\n".join([f"def f_{i}(): pass" for i in range(70)])
    payload = {
        "model": "local-llama",
        "messages": [
            {"role": "user", "content": big},
            {"role": "user", "content": "What functions exist?"},
        ],
        "stream": True,
    }
    captured = {}

    async def _capture_stream(p, settings):
        captured.update(p)
        for chunk in SSE_CHUNKS:
            yield chunk

    with patch("loop_middleware.orchestrator.forward_request",
               return_value=BACKEND_RESPONSE):
        with patch.object(_proxy_mod, "forward_request_stream",
                          side_effect=_capture_stream):
            client = TestClient(create_app())
            with client.stream("POST", "/v1/chat/completions", json=payload) as resp:
                resp.read()

    sent = str(captured.get("messages", ""))
    assert "context_file_v1" in sent
    assert big not in sent
