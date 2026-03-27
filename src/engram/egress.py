from __future__ import annotations
import json, time
from typing import AsyncIterator
import tiktoken

_ENC = tiktoken.get_encoding("cl100k_base")

def chunk_format(token: str, model: str, chunk_id: str) -> dict:
    return {"id": chunk_id, "object": "chat.completion.chunk",
            "created": int(time.time()), "model": model,
            "choices": [{"index": 0, "delta": {"content": token},
                          "finish_reason": None}]}

class EgressMonitor:
    def __init__(self, limit: int) -> None:
        self.limit = limit
        self._count = 0

    def add_tokens(self, n: int) -> None:
        self._count += n

    def add_text(self, text: str) -> None:
        self._count += len(_ENC.encode(text))

    def is_limit_exceeded(self) -> bool:
        return self._count >= self.limit

async def stream_tokens(tokens: list[str], model: str,
                         chunk_id: str) -> AsyncIterator[str]:
    for token in tokens:
        yield f"data: {json.dumps(chunk_format(token, model, chunk_id))}\n\n"
    yield "data: [DONE]\n\n"
