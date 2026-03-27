from __future__ import annotations
import json
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from loop_middleware.config import Settings
from loop_middleware.schemas import ChatCompletionRequest
from loop_middleware.orchestrator import orchestrate
from loop_middleware.repl.sandbox import ReplSandbox
import loop_middleware.proxy as _proxy

_settings = Settings()
_sandbox = ReplSandbox()


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield


def create_app(settings: Settings | None = None) -> FastAPI:
    _s = settings or _settings
    app = FastAPI(title="Loop Middleware", lifespan=lifespan)

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request, body: ChatCompletionRequest):
        session_id = request.headers.get("x-session-id", "default")
        if session_id not in _sandbox._sessions:
            _sandbox.create_session(session_id)
        result = await orchestrate(session_id, body.messages, _sandbox, _s,
                                   model=body.model)
        stats_header = {"X-Loop-Stats": json.dumps(result.stats)}
        if body.stream:
            stream_payload = dict(result.backend_payload, stream=True)
            async def _stream_gen():
                async for chunk in _proxy.forward_request_stream(stream_payload, _s):
                    yield chunk
            return StreamingResponse(_stream_gen(), media_type="text/event-stream",
                                     headers=stats_header)
        return JSONResponse(result.response, headers=stats_header)

    @app.get("/v1/models")
    async def list_models():
        return {"object": "list", "data": [{"id": "local-llama", "object": "model"}]}

    return app
