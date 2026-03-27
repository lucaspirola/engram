from __future__ import annotations
import logging
import litellm
from loop_middleware.schemas import ChatMessage

_log = logging.getLogger(__name__)

_META_PROMPT = (
    "Analyze the provided multi-turn conversation history. "
    "Summarize architectural decisions, constraints, and progress "
    "into a dense list of bullet points (max 10). Omit filler."
)

async def fold_history(tail: list[ChatMessage], model: str, max_tokens: int,
                       api_base: str = "") -> str:
    if not tail:
        return ""
    history_text = "\n".join(f"[{m.role.upper()}]: {m.content or ''}" for m in tail)
    kwargs: dict = dict(
        model=model,
        messages=[{"role": "system", "content": _META_PROMPT},
                  {"role": "user", "content": history_text}],
        max_tokens=max_tokens,
    )
    if api_base:
        kwargs["api_base"] = api_base
    try:
        response = await litellm.acompletion(**kwargs)
        return response.choices[0].message.content
    except Exception as exc:
        _log.warning("fold_history failed: %s", exc)
        return ""
