import pytest
from unittest.mock import patch, MagicMock
from loop_middleware.orchestrator import build_synthetic_prompt
from loop_middleware.schemas import ChatMessage
from loop_middleware.repl.sandbox import ReplSandbox

def test_build_synthetic_prompt_includes_repl_vars():
    head = ChatMessage(role="user", content="Refactor login function")
    prompt = build_synthetic_prompt(head, "• FastAPI • JWT", ["ctx_v1", "ctx_v2"])
    assert "ctx_v1" in prompt and "ctx_v2" in prompt

def test_build_synthetic_prompt_no_body_returns_head_content():
    head = ChatMessage(role="user", content="Say hello")
    assert build_synthetic_prompt(head, "", []) == "Say hello"

@pytest.mark.asyncio
async def test_orchestrate_no_body_skips_repl():
    from loop_middleware.orchestrator import orchestrate
    from loop_middleware.config import Settings

    msgs = [ChatMessage(role="user", content="Hello")]
    sb = ReplSandbox(); sb.create_session("s")

    with patch("loop_middleware.orchestrator.forward_request",
               return_value={"choices": [{"message": {"content": "Hi"}}]}):
        result = await orchestrate("s", msgs, sb, Settings())

    assert result.repl_vars_injected == []

@pytest.mark.asyncio
async def test_orchestrate_forwards_model_name():
    from loop_middleware.orchestrator import orchestrate
    from loop_middleware.config import Settings

    msgs = [ChatMessage(role="user", content="Hello")]
    sb = ReplSandbox(); sb.create_session("m1")
    captured = {}

    async def mock_forward(payload, s):
        captured.update(payload)
        return {"choices": [{"message": {"content": "Hi"}}]}

    with patch("loop_middleware.orchestrator.forward_request",
               side_effect=mock_forward):
        await orchestrate("m1", msgs, sb, Settings(),
                          model="deepseek/deepseek-coder-33b")

    assert captured.get("model") == "deepseek/deepseek-coder-33b"
