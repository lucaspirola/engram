"""Live E2E tests — require middleware at localhost:8888 and LLM at localhost:8080.

All tests are skipped automatically when the middleware is not reachable.
Uses real httpx (no mocks).
"""
from __future__ import annotations
import json
import uuid
import httpx
import pytest

MODEL = "GLM-4.7-Flash-REAP-23B-A3B-UD-Q4_K_XL.gguf"
MIDDLEWARE = "http://localhost:8888"
TIMEOUT = 60.0


def middleware_available() -> bool:
    try:
        r = httpx.get(f"{MIDDLEWARE}/v1/models", timeout=2)
        return r.status_code == 200
    except Exception:
        return False


live = pytest.mark.skipif(not middleware_available(), reason="middleware not running")


def _post(messages: list[dict], **kwargs) -> httpx.Response:
    payload = {"model": MODEL, "messages": messages, **kwargs}
    return httpx.post(
        f"{MIDDLEWARE}/v1/chat/completions",
        json=payload,
        timeout=TIMEOUT,
    )


def _stats(response: httpx.Response) -> dict:
    raw = response.headers.get("x-loop-stats", "{}")
    return json.loads(raw)


# ---------------------------------------------------------------------------
# 1. Models endpoint
# ---------------------------------------------------------------------------

@live
def test_live_models_endpoint():
    r = httpx.get(f"{MIDDLEWARE}/v1/models", timeout=10)
    assert r.status_code == 200
    body = r.json()
    assert "data" in body
    assert isinstance(body["data"], list)


# ---------------------------------------------------------------------------
# 2. Simple completion — basic smoke test
# ---------------------------------------------------------------------------

@live
def test_live_simple_completion():
    r = _post([{"role": "user", "content": "Say PONG and nothing else."}])
    assert r.status_code == 200
    body = r.json()
    assert "choices" in body
    content = body["choices"][0]["message"]["content"]
    assert isinstance(content, str) and len(content) > 0


# ---------------------------------------------------------------------------
# 3. X-Loop-Stats header present and valid JSON
# ---------------------------------------------------------------------------

@live
def test_live_stats_header_present():
    r = _post([{"role": "user", "content": "Say PING."}])
    assert r.status_code == 200
    assert "x-loop-stats" in r.headers
    stats = _stats(r)
    assert isinstance(stats, dict)
    for key in ("session_id", "model", "input_msg_count", "backend_tokens_sent"):
        assert key in stats, f"Missing key: {key}"


# ---------------------------------------------------------------------------
# 4. Body offloading — large assistant message pushed into REPL
# ---------------------------------------------------------------------------

@live
def test_live_body_offloading():
    # Build a message whose content is 80 lines (exceeds body_line_threshold=50)
    big_content = "\n".join(f"def handler_{i}(): pass" for i in range(80))
    messages = [
        {"role": "assistant", "content": big_content},
        {"role": "user", "content": "How many handlers are defined?"},
    ]
    r = _post(messages)
    assert r.status_code == 200
    stats = _stats(r)
    assert stats.get("body_offloaded", 0) >= 1, f"Expected offload; stats={stats}"
    # repl_vars is a list of variable name strings (e.g. ["context_file_v1"])
    repl_var_names = stats.get("repl_vars", [])
    assert len(repl_var_names) >= 1, f"Expected at least one REPL var; stats={stats}"


# ---------------------------------------------------------------------------
# 5. Streaming — SSE format, chunks, [DONE]
# ---------------------------------------------------------------------------

@live
def test_live_streaming_chunks():
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": "Count to 3."}],
        "stream": True,
    }
    with httpx.stream("POST", f"{MIDDLEWARE}/v1/chat/completions",
                      json=payload, timeout=TIMEOUT) as r:
        assert r.status_code == 200
        assert "text/event-stream" in r.headers.get("content-type", "")
        lines = []
        for line in r.iter_lines():
            lines.append(line)
    data_lines = [l for l in lines if l.startswith("data:")]
    assert len(data_lines) >= 1
    assert any("[DONE]" in l for l in data_lines)


# ---------------------------------------------------------------------------
# 6. Multi-turn fold — long conversation compresses tail
# ---------------------------------------------------------------------------

@live
def test_live_multi_turn_fold():
    # Build a 6-turn conversation large enough to trigger fold
    turns = []
    for i in range(3):
        turns.append({"role": "user", "content": f"Step {i}: describe component {i}."})
        turns.append({"role": "assistant",
                      "content": f"Component {i} handles responsibility {i}. " * 40})
    turns.append({"role": "user", "content": "Summarize the architecture."})
    r = _post(turns)
    assert r.status_code == 200
    stats = _stats(r)
    # tail_folded reports how many messages were in the tail segment
    assert stats.get("tail_folded", 0) > 0, f"Expected tail folding; stats={stats}"


# ---------------------------------------------------------------------------
# 7. Context cap — backend_tokens_sent <= cap
# ---------------------------------------------------------------------------

@live
def test_live_context_cap_respected():
    # Fill history with many tokens
    big = "word " * 400  # ~400 tokens
    messages = [{"role": "user", "content": big}] * 5
    messages.append({"role": "user", "content": "What is 1+1?"})
    r = _post(messages)
    assert r.status_code == 200
    stats = _stats(r)
    cap = stats.get("cap_tokens", 8192)
    sent = stats.get("backend_tokens_sent", 0)
    assert sent <= cap, f"Sent {sent} > cap {cap}; stats={stats}"


# ---------------------------------------------------------------------------
# 8. Session persistence — REPL var survives across requests
# ---------------------------------------------------------------------------

@live
def test_live_session_persistence():
    session_id = f"e2e-{uuid.uuid4().hex[:8]}"
    big_content = "\n".join(f"def handler_{i}(): pass" for i in range(80))
    # First request: inject a large body, triggering REPL offload
    r1 = httpx.post(
        f"{MIDDLEWARE}/v1/chat/completions",
        json={"model": MODEL,
              "messages": [
                  {"role": "assistant", "content": big_content},
                  {"role": "user", "content": "Acknowledge receipt."},
              ]},
        headers={"x-session-id": session_id},
        timeout=TIMEOUT,
    )
    assert r1.status_code == 200
    stats1 = _stats(r1)
    assert stats1.get("body_offloaded", 0) >= 1

    # Second request: same session, no large body — variable already in REPL
    r2 = httpx.post(
        f"{MIDDLEWARE}/v1/chat/completions",
        json={"model": MODEL,
              "messages": [{"role": "user", "content": "What session are we in?"}]},
        headers={"x-session-id": session_id},
        timeout=TIMEOUT,
    )
    assert r2.status_code == 200
    stats2 = _stats(r2)
    # No new body offloaded on the second request
    assert stats2.get("body_offloaded", 0) == 0, f"Unexpected offload on second request; stats={stats2}"


# ---------------------------------------------------------------------------
# 9. Model name forwarded correctly
# ---------------------------------------------------------------------------

@live
def test_live_model_name_forwarded():
    r = _post([{"role": "user", "content": "Say OK."}])
    assert r.status_code == 200
    stats = _stats(r)
    assert stats.get("model") == MODEL, f"Model mismatch; stats={stats}"


# ---------------------------------------------------------------------------
# 10. System prompt not offloaded
# ---------------------------------------------------------------------------

@live
def test_live_system_prompt_not_offloaded():
    # 80-line system prompt — system messages are never offloaded to REPL
    sys_content = "\n".join(f"Rule {i}: follow guideline {i}." for i in range(80))
    messages = [
        {"role": "system", "content": sys_content},
        {"role": "user", "content": "What are the rules?"},
    ]
    r = _post(messages)
    assert r.status_code == 200
    stats = _stats(r)
    assert stats.get("body_offloaded", 0) == 0, \
        f"System prompt should not be offloaded; stats={stats}"
