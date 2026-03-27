from __future__ import annotations
from typing import Any, Literal, Optional
from pydantic import BaseModel, field_validator, model_validator

VALID_ROLES = {"system", "user", "assistant", "tool", "function"}


class ChatMessage(BaseModel):
    role: str
    content: Optional[str] = None
    name: Optional[str] = None
    tool_calls: Optional[list[dict[str, Any]]] = None
    tool_call_id: Optional[str] = None

    @field_validator("role")
    @classmethod
    def role_must_be_valid(cls, v: str) -> str:
        if v not in VALID_ROLES:
            raise ValueError(f"role must be one of {VALID_ROLES}")
        return v


class ChatCompletionRequest(BaseModel):
    model: str
    messages: list[ChatMessage]
    stream: bool = False
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    model_config = {"extra": "allow"}

    @model_validator(mode="after")
    def messages_not_empty(self) -> ChatCompletionRequest:
        if not self.messages:
            raise ValueError("messages must not be empty")
        return self


class ChatCompletionChunk(BaseModel):
    id: str
    object: Literal["chat.completion.chunk"] = "chat.completion.chunk"
    created: int
    model: str
    choices: list[dict[str, Any]]
