from __future__ import annotations
import litellm
from loop_middleware.schemas import ChatMessage

_META_PROMPT = (
    "Analyze the provided multi-turn conversation history. "
    "Summarize architectural decisions, constraints, and progress "
    "into a dense list of bullet points (max 10). Omit filler."
)

async def fold_history(tail: list[ChatMessage], model: str, max_tokens: int) -> str:
    if not tail:
        return ""
    history_text = "\n".join(f"[{m.role.upper()}]: {m.content or ''}" for m in tail)
    response = await litellm.acompletion(
        model=model,
        messages=[{"role": "system", "content": _META_PROMPT},
                  {"role": "user", "content": history_text}],
        max_tokens=max_tokens,
    )
    return response.choices[0].message.content
