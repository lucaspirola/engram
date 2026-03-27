"""Structured pipeline event logger for ENGRAM instrumentation.

Writes JSON-lines to ENGRAM_PIPELINE_LOG when set. Zero overhead when unset.
Each event is one JSON object per line with stage, tokens, decision, and preview.
"""
from __future__ import annotations
import json
import os
import time
from pathlib import Path
from typing import Any

_LOG_PATH: Path | None = None


def _get_log_path() -> Path | None:
    global _LOG_PATH
    if _LOG_PATH is None:
        raw = os.environ.get("ENGRAM_PIPELINE_LOG", "")
        _LOG_PATH = Path(raw) if raw else False  # type: ignore[assignment]
    return _LOG_PATH if _LOG_PATH else None


def log(
    stage: str,
    label: str,
    description: str,
    highlight: str,
    turn: int = 0,
    agent: str = "",
    data: dict[str, Any] | None = None,
) -> None:
    path = _get_log_path()
    if not path:
        return
    event = {
        "ts": time.time(),
        "turn": turn,
        "agent": agent,
        "stage": stage,
        "label": label,
        "description": description,
        "highlight": highlight,
        "data": data or {},
    }
    with open(path, "a") as f:
        f.write(json.dumps(event) + "\n")


def clear() -> None:
    path = _get_log_path()
    if path:
        path.write_text("")


def _preview(text: str, max_chars: int = 300) -> str:
    if not text:
        return ""
    text = text.strip()
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + f"… [{len(text) - max_chars} chars omitted]"


def _msg_previews(messages: list[dict], max_per_msg: int = 150) -> list[dict]:
    out = []
    for m in messages:
        content = m.get("content") or ""
        out.append({"role": m.get("role", "?"), "preview": _preview(content, max_per_msg),
                    "chars": len(content)})
    return out
