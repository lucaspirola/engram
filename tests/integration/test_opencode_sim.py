"""
Deep verification: simulates real OpenCode interaction patterns.
OpenCode sends system prompts, large file contents, multi-turn history,
streams responses, uses full model paths, and may include tool_call messages.
"""
import os
import pytest
import tempfile
from unittest.mock import AsyncMock, patch
from fastapi.testclient import TestClient

from loop_middleware.config import Settings
from loop_middleware.main import create_app
from loop_middleware.memory.hgmem import HGMem
from loop_middleware.orchestrator import orchestrate
from loop_middleware.repl.sandbox import ReplSandbox
from loop_middleware.schemas import ChatMessage

# Realistic large file: 80 handlers, 240+ lines
LARGE_FILE = "\n".join([
    f"def handler_{i}(request, response):\n    # TODO: implement\n    pass"
    for i in range(80)
])

BACKEND_RESPONSE = {
    "id": "oc1", "object": "chat.completion",
    "choices": [{"message": {"role": "assistant", "content": "Done"}}],
}


def test_initial_context_load_returns_200():
    """OpenCode turn 1: system + large file + user query returns 200 OK."""
    payload = {
        "model": "deepseek/deepseek-coder-33b-instruct",
        "messages": [
            {"role": "system", "content": "You are a senior Python developer."},
            {"role": "user", "content": LARGE_FILE},
            {"role": "user", "content": "List all handler functions."},
        ],
    }
    with patch("loop_middleware.orchestrator.forward_request",
               return_value=BACKEND_RESPONSE):
        with patch("loop_middleware.orchestrator.fold_history", return_value=""):
            resp = TestClient(create_app()).post("/v1/chat/completions", json=payload)
    assert resp.status_code == 200


def test_file_edit_request_offloads_file_to_repl():
    """Large file with edit instruction: raw file must NOT reach backend."""
    payload = {
        "model": "local-llama",
        "messages": [
            {"role": "system", "content": "You edit Python code."},
            {"role": "user", "content": LARGE_FILE},
            {"role": "user", "content": "Add type hints to all handlers."},
        ],
    }
    captured = {}

    async def capture(p, s):
        captured.update(p)
        return BACKEND_RESPONSE

    with patch("loop_middleware.orchestrator.forward_request", side_effect=capture):
        with patch("loop_middleware.orchestrator.fold_history", return_value=""):
            TestClient(create_app()).post("/v1/chat/completions", json=payload)

    content = str(captured.get("messages", ""))
    assert "context_file_v1" in content
    assert LARGE_FILE not in content


def test_multi_file_analysis_five_files_all_offloaded():
    """5 large files: context_file_v1..v5 all referenced in synthetic prompt."""
    messages = [{"role": "system", "content": "Analyse the codebase."}]
    for i in range(5):
        messages.append({"role": "user",
                          "content": LARGE_FILE.replace("handler", f"fn_f{i}")})
    messages.append({"role": "user", "content": "Find duplicated logic."})
    captured = {}

    async def capture(p, s):
        captured.update(p)
        return BACKEND_RESPONSE

    with patch("loop_middleware.orchestrator.forward_request", side_effect=capture):
        with patch("loop_middleware.orchestrator.fold_history", return_value=""):
            TestClient(create_app()).post("/v1/chat/completions",
                                         json={"model": "local-llama",
                                               "messages": messages})

    content = str(captured.get("messages", ""))
    for i in range(1, 6):
        assert f"context_file_v{i}" in content


@pytest.mark.asyncio
async def test_growing_history_triggers_fold():
    """5-turn conversation: fold_history called because tail is non-empty."""
    history = []
    for i in range(5):
        history.append(ChatMessage(role="user", content=f"Turn {i} question"))
        history.append(ChatMessage(role="assistant", content=f"Turn {i} long answer"))
    history.append(ChatMessage(role="user", content="Final question"))

    sb = ReplSandbox(); sb.create_session("grow")
    fold_called = []

    async def mock_fold(tail, model, max_tok, api_base=""):
        fold_called.append(len(tail))
        return "Prior turns summarised"

    with patch("loop_middleware.orchestrator.HGMem") as mock_mem_cls:
        mock_mem_cls.return_value.init = AsyncMock()
        mock_mem_cls.return_value.get_all_constraints = AsyncMock(return_value=[])
        with patch("loop_middleware.orchestrator.fold_history", side_effect=mock_fold):
            with patch("loop_middleware.orchestrator.forward_request",
                       return_value=BACKEND_RESPONSE):
                result = await orchestrate("grow", history, sb, Settings())

    assert fold_called, "fold_history must be called for multi-turn history"
    assert result.compressed_tail


@pytest.mark.asyncio
async def test_simple_query_no_repl_offloading():
    """Short message: no body detection, no REPL vars, direct passthrough."""
    msgs = [ChatMessage(role="user", content="What is 2+2?")]
    sb = ReplSandbox(); sb.create_session("simple")

    with patch("loop_middleware.orchestrator.HGMem") as mock_mem_cls:
        mock_mem_cls.return_value.init = AsyncMock()
        mock_mem_cls.return_value.get_all_constraints = AsyncMock(return_value=[])
        with patch("loop_middleware.orchestrator.forward_request",
                   return_value=BACKEND_RESPONSE):
            result = await orchestrate("simple", msgs, sb, Settings())

    assert result.repl_vars_injected == []


@pytest.mark.asyncio
async def test_system_prompt_not_offloaded_even_if_long():
    """System messages (80+ lines) must go to tail, never to REPL body."""
    long_system = "\n".join(["System instruction line."] * 80)
    msgs = [
        ChatMessage(role="system", content=long_system),
        ChatMessage(role="user", content="Hello"),
    ]
    sb = ReplSandbox(); sb.create_session("sys_exempt")

    with patch("loop_middleware.orchestrator.HGMem") as mock_mem_cls:
        mock_mem_cls.return_value.init = AsyncMock()
        mock_mem_cls.return_value.get_all_constraints = AsyncMock(return_value=[])
        with patch("loop_middleware.orchestrator.forward_request",
                   return_value=BACKEND_RESPONSE):
            with patch("loop_middleware.orchestrator.fold_history", return_value=""):
                result = await orchestrate("sys_exempt", msgs, sb, Settings())

    assert result.repl_vars_injected == []


def test_tool_calls_message_accepted():
    """Payloads with tool_calls/tool messages must be accepted (not 422)."""
    payload = {
        "model": "gpt-4o",
        "messages": [
            {"role": "user", "content": "Run the tests"},
            {"role": "assistant", "content": None,
             "tool_calls": [{"id": "tc1", "type": "function",
                              "function": {"name": "run_tests", "arguments": "{}"}}]},
            {"role": "tool", "content": "All tests passed", "tool_call_id": "tc1"},
            {"role": "user", "content": "Great, commit."},
        ],
    }
    with patch("loop_middleware.orchestrator.forward_request",
               return_value=BACKEND_RESPONSE):
        with patch("loop_middleware.orchestrator.fold_history", return_value=""):
            resp = TestClient(create_app()).post("/v1/chat/completions", json=payload)
    assert resp.status_code == 200


def test_model_name_forwarded_to_backend():
    """Exact model name from the client must appear in the backend request."""
    model_name = "deepseek/deepseek-coder-33b-instruct"
    captured = {}

    async def capture(p, s):
        captured.update(p)
        return BACKEND_RESPONSE

    with patch("loop_middleware.orchestrator.forward_request", side_effect=capture):
        TestClient(create_app()).post(
            "/v1/chat/completions",
            json={"model": model_name,
                  "messages": [{"role": "user", "content": "Hello"}]})

    assert captured.get("model") == model_name


@pytest.mark.asyncio
async def test_session_continuity_repl_vars_persist():
    """REPL vars from request 1 must still be in the namespace after request 2."""
    sb = ReplSandbox(); sb.create_session("sess")
    big = "\n".join([f"val_{i} = {i}" for i in range(60)])

    with patch("loop_middleware.orchestrator.HGMem") as mock_mem_cls:
        mock_mem_cls.return_value.init = AsyncMock()
        mock_mem_cls.return_value.get_all_constraints = AsyncMock(return_value=[])
        with patch("loop_middleware.orchestrator.forward_request",
                   return_value=BACKEND_RESPONSE):
            r1 = await orchestrate(
                "sess",
                [ChatMessage(role="user", content=big),
                 ChatMessage(role="user", content="Load this")],
                sb, Settings())

    assert r1.repl_vars_injected
    var = r1.repl_vars_injected[0]
    ns = sb.get_namespace("sess")
    assert var in ns
    assert ns[var] == big


@pytest.mark.asyncio
async def test_stored_constraint_appears_in_payload():
    """A persisted HGMem constraint must appear in the backend payload."""
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db_path = f.name
    try:
        mem = HGMem(db_path); await mem.init()
        await mem.add_constraint("Avoid dynamic code generation")

        sb = ReplSandbox(); sb.create_session("constr")
        captured = {}

        async def capture(p, s):
            captured.update(p)
            return BACKEND_RESPONSE

        with patch("loop_middleware.orchestrator.forward_request",
                   side_effect=capture):
            await orchestrate(
                "constr",
                [ChatMessage(role="user", content="Optimise the parser")],
                sb, Settings(db_path=db_path))

        assert "Avoid dynamic code generation" in str(captured.get("messages", ""))
    finally:
        os.unlink(db_path)


@pytest.mark.asyncio
async def test_context_cap_enforced_in_full_pipeline():
    """With a tight cap, the synthetic prompt must be truncated to fit."""
    import tiktoken
    _enc = tiktoken.get_encoding("cl100k_base")

    # Use body_token_threshold=200 so 300-token messages are classified as body
    # (offloaded to REPL vars), generating a synthetic prompt from the template
    big = "word " * 300  # ~300 tokens, exceeds body_token_threshold=200
    msgs = [ChatMessage(role="user", content=big) for _ in range(4)]
    msgs.append(ChatMessage(role="user", content="Question"))

    sb = ReplSandbox(); sb.create_session("cap_e2e")
    captured = {}

    async def capture(p, s):
        captured.update(p)
        return BACKEND_RESPONSE

    # cap=50 ensures the template (referencing 4 REPL vars + head + template boilerplate)
    # exceeds the limit and forces _truncate_to_cap to truncate content
    settings = Settings(max_backend_context_tokens=50, body_token_threshold=200)
    with patch("loop_middleware.orchestrator.HGMem") as mock_mem_cls:
        mock_mem_cls.return_value.init = AsyncMock()
        mock_mem_cls.return_value.get_all_constraints = AsyncMock(return_value=[])
        with patch("loop_middleware.orchestrator.forward_request", side_effect=capture):
            await orchestrate("cap_e2e", msgs, sb, settings)

    total = sum(len(_enc.encode(m.get("content") or ""))
                for m in captured.get("messages", []))
    assert total <= 50
