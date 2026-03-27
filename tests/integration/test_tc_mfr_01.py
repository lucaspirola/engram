"""TC-MFR-01: Massive File Read — proxy must NOT forward raw files to backend."""
import pytest
import tiktoken
from unittest.mock import patch
from loop_middleware.schemas import ChatMessage
from loop_middleware.deconstructor import deconstruct
from loop_middleware.orchestrator import orchestrate
from loop_middleware.repl.sandbox import ReplSandbox
from loop_middleware.config import Settings

_ENC = tiktoken.get_encoding("cl100k_base")
LARGE_FILE = "\n".join([f"def func_{i}(x): return x + {i}" for i in range(200)])
BIG_PAYLOAD = ([ChatMessage(role="system", content="Be helpful")]
               + [ChatMessage(role="user", content=LARGE_FILE) for _ in range(10)]
               + [ChatMessage(role="user", content='Find functions named "func_5"')])

def test_mfr_large_files_go_to_repl():
    settings = Settings()
    result = deconstruct(BIG_PAYLOAD, settings.body_line_threshold,
                         settings.body_token_threshold)
    assert len(result.body_messages) == 10
    assert len(result.tail) == 1  # only system message

@pytest.mark.asyncio
async def test_mfr_backend_receives_synthetic_prompt_not_raw_files():
    settings = Settings()
    sb = ReplSandbox(); sb.create_session("mfr")
    captured = {}

    async def mock_forward(payload, s):
        captured.update(payload)
        return {"choices": [{"message": {"content": "Found func_5 in ctx_v1"}}]}

    with patch("loop_middleware.orchestrator.forward_request", side_effect=mock_forward):
        with patch("loop_middleware.orchestrator.fold_history", return_value="• system"):
            await orchestrate("mfr", BIG_PAYLOAD, sb, settings)

    sent_content = captured["messages"][-1]["content"]
    assert "context_file_v" in sent_content   # references REPL vars
    assert LARGE_FILE not in sent_content      # raw file NOT forwarded
    # Quantitative: synthetic prompt must be under 600 tokens (not 100K)
    assert len(_ENC.encode(sent_content)) < 600
