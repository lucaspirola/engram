import pytest, json
from loop_middleware.egress import chunk_format, EgressMonitor, stream_tokens

def test_chunk_format_matches_openai_spec():
    chunk = chunk_format("Hello", "local-llama", "c1")
    assert chunk["object"] == "chat.completion.chunk"
    assert chunk["choices"][0]["delta"]["content"] == "Hello"

def test_egress_monitor_not_exceeded_initially():
    assert not EgressMonitor(limit=1500).is_limit_exceeded()

def test_egress_monitor_tracks_tokens():
    m = EgressMonitor(limit=10)
    m.add_tokens(11)
    assert m.is_limit_exceeded()

@pytest.mark.asyncio
async def test_stream_tokens_yields_sse_lines():
    chunks = [line async for line in stream_tokens(["Hi", "!"], "m", "x")]
    assert chunks[-1] == "data: [DONE]\n\n"
    assert all(c.startswith("data: ") for c in chunks[:-1])
