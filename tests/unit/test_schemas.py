import pytest
from pydantic import ValidationError
from loop_middleware.schemas import ChatCompletionRequest, ChatMessage


def test_valid_request():
    req = ChatCompletionRequest(model="local-llama",
                                messages=[{"role": "user", "content": "hi"}])
    assert req.model == "local-llama"


def test_empty_messages_raises():
    with pytest.raises(ValidationError):
        ChatCompletionRequest(model="x", messages=[])


def test_invalid_role_raises():
    with pytest.raises(ValidationError):
        ChatMessage(role="alien", content="hi")


def test_stream_defaults_false():
    req = ChatCompletionRequest(model="m",
                                messages=[{"role": "user", "content": "x"}])
    assert req.stream is False


def test_tool_calls_round_trip():
    msg = ChatMessage(role="assistant", content=None,
                      tool_calls=[{"id": "tc1", "type": "function",
                                   "function": {"name": "run", "arguments": "{}"}}])
    assert msg.tool_calls[0]["id"] == "tc1"
