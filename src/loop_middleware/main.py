from __future__ import annotations
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from loop_middleware.config import Settings
from loop_middleware.schemas import ChatCompletionRequest
import loop_middleware.proxy as proxy

_settings = Settings()

@asynccontextmanager
async def lifespan(app: FastAPI):
    yield  # DB init added in Task 9

def create_app(settings: Settings | None = None) -> FastAPI:
    _s = settings or _settings
    app = FastAPI(title="Loop Middleware", lifespan=lifespan)

    @app.post("/v1/chat/completions")
    async def chat_completions(body: ChatCompletionRequest):
        result = await proxy.forward_request(body.model_dump(), _s)
        return JSONResponse(result)

    @app.get("/v1/models")
    async def list_models():
        return {"object": "list", "data": [{"id": "local-llama", "object": "model"}]}

    return app
