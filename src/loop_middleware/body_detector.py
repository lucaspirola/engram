from __future__ import annotations
from dataclasses import dataclass
import tiktoken

_ENC = tiktoken.get_encoding("cl100k_base")

@dataclass
class BodyDetection:
    flagged: bool
    reason: str
    token_count: int
    line_count: int

def is_body(content: str, line_threshold: int, token_threshold: int,
            role: str = "user") -> BodyDetection:
    if role in ("tool", "system"):
        toks = len(_ENC.encode(content))
        return BodyDetection(False, f"{role} role exempt", toks, content.count("\n"))
    lines = content.count("\n") + 1
    tokens = len(_ENC.encode(content))
    if lines >= line_threshold:
        return BodyDetection(True, f"line count {lines} >= {line_threshold}", tokens, lines)
    if tokens >= token_threshold:
        return BodyDetection(True, f"token count {tokens} >= {token_threshold}", tokens, lines)
    return BodyDetection(False, "below thresholds", tokens, lines)
