import pytest, tempfile, os
from loop_middleware.deconstructor import deconstruct
from loop_middleware.schemas import ChatMessage
from loop_middleware.repl.executor import execute_code
from loop_middleware.repl.sandbox import ReplSandbox

BIG = "\n".join([f"def f_{i}(): pass" for i in range(70)])

def test_tool_role_not_flagged_as_body():
    """tool-role messages go to tail, never to body (spec requirement)."""
    msgs = [ChatMessage(role="user", content="Run tests"),
            ChatMessage(role="tool", content=BIG),
            ChatMessage(role="user", content="What failed?")]
    result = deconstruct(msgs, 50, 1000)
    assert len(result.body_messages) == 0
    assert any(m.role == "tool" for m in result.tail)

def test_repl_timeout_returns_error_flag():
    sb = ReplSandbox(); sb.create_session("t")
    result = execute_code("while True: pass", sb.get_namespace("t"), timeout=0.3)
    assert result.timed_out is True

@pytest.mark.asyncio
async def test_constraints_injected_into_backend_prompt():
    """Stored constraints must appear in the final prompt sent to backend (not filtered by summarization)."""
    import tempfile, os
    from unittest.mock import patch
    from loop_middleware.memory.hgmem import HGMem
    from loop_middleware.orchestrator import orchestrate
    from loop_middleware.repl.sandbox import ReplSandbox
    from loop_middleware.config import Settings

    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db_path = f.name
    try:
        mem = HGMem(db_path)
        await mem.init()
        await mem.add_constraint("Do not use Python 2 syntax")

        msgs = [ChatMessage(role="user", content="Refactor main.py")]
        sb = ReplSandbox(); sb.create_session("ec")
        captured = {}

        async def mock_forward(payload, s):
            captured.update(payload)
            return {"choices": [{"message": {"content": "Done"}}]}

        settings = Settings(db_path=db_path)
        with patch("loop_middleware.orchestrator.forward_request", side_effect=mock_forward):
            await orchestrate("ec", msgs, sb, settings)

        sent_content = str(captured.get("messages", ""))
        assert "Do not use Python 2 syntax" in sent_content
    finally:
        os.unlink(db_path)
