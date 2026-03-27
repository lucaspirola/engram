"""TC-PERF-01: Proxy overhead <150ms (excluding LLM inference)."""
import pytest
import time
from unittest.mock import patch
from loop_middleware.schemas import ChatMessage
from loop_middleware.orchestrator import orchestrate
from loop_middleware.repl.sandbox import ReplSandbox
from loop_middleware.config import Settings

SHORT_PAYLOAD = [ChatMessage(role="user", content="Hello, world")]
MEDIUM_PAYLOAD = (
    [ChatMessage(role="system", content="Be helpful")]
    + [ChatMessage(role="user", content=f"Message {i}") for i in range(15)]
    + [ChatMessage(role="user", content="What is 2+2?")]
)

@pytest.mark.asyncio
async def test_proxy_overhead_short_payload_under_150ms():
    sb = ReplSandbox(); sb.create_session("perf1")
    async def instant_forward(payload, s):
        return {"choices": [{"message": {"content": "4"}}]}
    start = time.perf_counter()
    with patch("loop_middleware.orchestrator.forward_request", side_effect=instant_forward):
        with patch("loop_middleware.orchestrator.fold_history", return_value=""):
            await orchestrate("perf1", SHORT_PAYLOAD, sb, Settings())
    elapsed = time.perf_counter() - start
    assert elapsed < 0.150, f"Proxy overhead {elapsed*1000:.1f}ms exceeds 150ms"

@pytest.mark.asyncio
async def test_proxy_overhead_medium_payload_under_150ms():
    sb = ReplSandbox(); sb.create_session("perf2")
    async def instant_forward(payload, s):
        return {"choices": [{"message": {"content": "4"}}]}
    start = time.perf_counter()
    with patch("loop_middleware.orchestrator.forward_request", side_effect=instant_forward):
        with patch("loop_middleware.orchestrator.fold_history", return_value="• summary"):
            await orchestrate("perf2", MEDIUM_PAYLOAD, sb, Settings())
    elapsed = time.perf_counter() - start
    assert elapsed < 0.150, f"Proxy overhead {elapsed*1000:.1f}ms exceeds 150ms"
