import pytest
from unittest.mock import patch, MagicMock
from loop_middleware.history_fold import fold_history
from loop_middleware.schemas import ChatMessage

HISTORY = [ChatMessage(role="user", content="Build a FastAPI app"),
           ChatMessage(role="assistant", content="Starting with main.py")] * 5
MOCK_SUMMARY = "• FastAPI app • Pydantic v2 • main.py entry"

@pytest.fixture
def mock_response():
    resp = MagicMock()
    resp.choices[0].message.content = MOCK_SUMMARY
    return resp

@pytest.mark.asyncio
async def test_fold_returns_summary(mock_response):
    with patch("loop_middleware.history_fold.litellm.acompletion",
               return_value=mock_response):
        result = await fold_history(HISTORY, "ollama/mistral", 300)
    assert result == MOCK_SUMMARY

@pytest.mark.asyncio
async def test_fold_empty_returns_empty():
    result = await fold_history([], "ollama/mistral", 300)
    assert result == ""

@pytest.mark.asyncio
async def test_fold_sends_summarization_prompt(mock_response):
    with patch("loop_middleware.history_fold.litellm.acompletion",
               return_value=mock_response) as mock_call:
        await fold_history(HISTORY, "ollama/mistral", 300)
    sent_messages = mock_call.call_args[1]["messages"]
    system_prompt = sent_messages[0]["content"].lower()
    assert "summarize" in system_prompt or "bullet" in system_prompt

@pytest.mark.asyncio
async def test_fold_history_graceful_on_litellm_failure():
    with patch("loop_middleware.history_fold.litellm.acompletion",
               side_effect=Exception("connection refused")):
        result = await fold_history(HISTORY, "ollama/mistral", 300)
    assert result == ""

@pytest.mark.asyncio
async def test_fold_history_passes_api_base(mock_response):
    with patch("loop_middleware.history_fold.litellm.acompletion",
               return_value=mock_response) as mock_call:
        await fold_history(HISTORY, "openai/local", 300, api_base="http://localhost:8080/v1")
    kwargs = mock_call.call_args[1]
    assert kwargs.get("api_base") == "http://localhost:8080/v1"
