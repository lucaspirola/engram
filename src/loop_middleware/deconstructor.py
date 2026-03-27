from __future__ import annotations
from dataclasses import dataclass, field
from loop_middleware.schemas import ChatMessage
from loop_middleware.body_detector import is_body

@dataclass
class DeconstructedPayload:
    head: ChatMessage
    tail: list[ChatMessage] = field(default_factory=list)
    body_messages: list[ChatMessage] = field(default_factory=list)

def deconstruct(messages: list[ChatMessage], line_threshold: int,
                token_threshold: int) -> DeconstructedPayload:
    if not messages:
        raise ValueError("messages must not be empty")
    head = messages[-1]
    tail, body = [], []
    for msg in messages[:-1]:
        det = is_body(msg.content or "", line_threshold, token_threshold, msg.role)
        (body if det.flagged else tail).append(msg)
    return DeconstructedPayload(head=head, tail=tail, body_messages=body)
