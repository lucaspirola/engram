from __future__ import annotations
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from loop_middleware.config import Settings
from loop_middleware.schemas import ChatCompletionRequest
from loop_middleware.orchestrator import orchestrate
from loop_middleware.repl.sandbox import ReplSandbox

_settings = Settings()
_sandbox = ReplSandbox()

@asynccontextmanager
async def lifespan(app: FastAPI):
    yield  # DB init added in Task 9

def create_app(settings: Settings | None = None) -> FastAPI:
    _s = settings or _settings
    app = FastAPI(title="Loop Middleware", lifespan=lifespan)

    @app.post("/v1/chat/completions")
    async def chat_completions(body: ChatCompletionRequest):
        session_id = "default"  # Task 9 spec doesn't require x-session-id header yet
        if session_id not in _sandbox._sessions:
            _sandbox.create_session(session_id)
        result = await orchestrate(session_id, body.messages, _sandbox, _s)
        return JSONResponse(result.response)

    @app.get("/v1/models")
    async def list_models():
        return {"object": "list", "data": [{"id": "local-llama", "object": "model"}]}

    return app
