import pytest
import tiktoken
from unittest.mock import patch
from loop_middleware.orchestrator import orchestrate, _truncate_to_cap
from loop_middleware.repl.sandbox import ReplSandbox
from loop_middleware.config import Settings
from loop_middleware.schemas import ChatMessage

_ENC = tiktoken.get_encoding("cl100k_base")


def _token_count(messages):
    return sum(len(_ENC.encode(m.get("content") or "")) for m in messages)


def test_small_payload_passes_through_unchanged():
    msgs = [{"role": "user", "content": "Hello"}]
    assert _truncate_to_cap(msgs, cap=8192) == msgs


def test_payload_over_cap_is_truncated():
    big = "word " * 200  # ~200 tokens
    msgs = [
        {"role": "system", "content": "Be helpful"},
        {"role": "user", "content": big},
        {"role": "assistant", "content": big},
        {"role": "user", "content": "Final question"},
    ]
    result = _truncate_to_cap(msgs, cap=100)
    assert _token_count(result) <= 100


def test_cap_value_read_from_settings():
    assert Settings(max_backend_context_tokens=512).max_backend_context_tokens == 512


@pytest.mark.asyncio
async def test_truncation_applied_before_forwarding():
    big = "x " * 600  # ~600 tokens per message
    msgs = [ChatMessage(role="user", content=big) for _ in range(5)]
    msgs.append(ChatMessage(role="user", content="Summarise all of it"))
    sb = ReplSandbox(); sb.create_session("cap_test")
    captured = {}

    async def mock_forward(payload, s):
        captured.update(payload)
        return {"choices": [{"message": {"content": "Done"}}]}

    with patch("loop_middleware.orchestrator.forward_request", side_effect=mock_forward):
        with patch("loop_middleware.orchestrator.fold_history", return_value=""):
            await orchestrate("cap_test", msgs, sb,
                              Settings(max_backend_context_tokens=300))

    assert _token_count(captured.get("messages", [])) <= 300
