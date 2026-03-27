"""TC-HC-02: History Compression — 6K+ tokens → <300 tokens."""
import pytest
from unittest.mock import patch
import tiktoken
from loop_middleware.history_fold import fold_history
from loop_middleware.schemas import ChatMessage

_ENC = tiktoken.get_encoding("cl100k_base")
LONG_MSG = "Detailed project architecture discussion. " * 50
HISTORY = [ChatMessage(role="user" if i % 2 == 0 else "assistant",
                       content=LONG_MSG) for i in range(20)]

def test_hc_input_exceeds_4000_tokens():
    total = sum(len(_ENC.encode(m.content or "")) for m in HISTORY)
    assert total > 4000

@pytest.mark.asyncio
async def test_hc_output_under_300_tokens():
    summary = "• FastAPI • Pydantic v2 • JWT auth • No Python 2"
    with patch("loop_middleware.history_fold.litellm.acompletion") as mock:
        mock.return_value.choices[0].message.content = summary
        result = await fold_history(HISTORY, "ollama/mistral", 300)
    assert len(_ENC.encode(result)) < 300
    assert result != ""
