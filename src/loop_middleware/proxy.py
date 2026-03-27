from __future__ import annotations
from typing import AsyncIterator
import httpx
from loop_middleware.config import Settings

async def forward_request(payload: dict, settings: Settings) -> dict:
    async with httpx.AsyncClient() as client:
        resp = await client.post(
            f"{settings.backend_url}/v1/chat/completions",
            json=payload, timeout=120.0)
        resp.raise_for_status()
        return resp.json()


async def forward_request_stream(
    payload: dict, settings: Settings
) -> AsyncIterator[bytes]:
    """Stream raw SSE bytes from the backend."""
    async with httpx.AsyncClient() as client:
        async with client.stream(
            "POST",
            f"{settings.backend_url}/v1/chat/completions",
            json=payload, timeout=120.0,
        ) as resp:
            resp.raise_for_status()
            async for chunk in resp.aiter_bytes():
                yield chunk
