from __future__ import annotations
from dataclasses import dataclass, field
from loop_middleware.config import Settings
from loop_middleware.schemas import ChatMessage
from loop_middleware.deconstructor import deconstruct
from loop_middleware.history_fold import fold_history
from loop_middleware.repl.sandbox import ReplSandbox
from loop_middleware.repl.executor import extract_repl_blocks, execute_code
from loop_middleware.proxy import forward_request
from loop_middleware.memory.hgmem import HGMem
import tiktoken as _tiktoken

_TIKTOKEN_ENC = _tiktoken.get_encoding("cl100k_base")


def _count_msg_tokens(messages: list[dict]) -> int:
    return sum(len(_TIKTOKEN_ENC.encode(m.get("content") or "")) for m in messages)


def _truncate_to_cap(messages: list[dict], cap: int) -> list[dict]:
    """Reduce messages to fit within cap tokens.
    Preserves system messages and the final user message.
    Drops oldest non-system messages first; hard-truncates content as last resort."""
    if _count_msg_tokens(messages) <= cap:
        return messages
    system_msgs = [m for m in messages if m.get("role") == "system"]
    non_system = [m for m in messages if m.get("role") != "system"]
    if not non_system:
        return messages
    head_msg = non_system[-1]
    tail_msgs = non_system[:-1]
    while tail_msgs and _count_msg_tokens(system_msgs + tail_msgs + [head_msg]) > cap:
        tail_msgs.pop(0)
    result = system_msgs + tail_msgs + [head_msg]
    # Last resort: truncate content of final message 10% at a time
    while _count_msg_tokens(result) > cap:
        last = result[-1]
        tokens = _TIKTOKEN_ENC.encode(last.get("content") or "")
        new_len = max(0, int(len(tokens) * 0.9))
        result[-1] = dict(last, content=_TIKTOKEN_ENC.decode(tokens[:new_len]))
        if new_len == 0:
            break
    return result


_SYNTHETIC_TEMPLATE = (
    "You are an expert developer. The following files are too large for direct "
    "context and have been loaded into the Python REPL as variables: {var_list}.\n\n"
    "Historical Context:\n{compressed_tail}\n\n"
    "User Request:\n{head_content}\n\n"
    "Write a Python script in ```repl blocks to search the variables and answer."
)

@dataclass
class OrchestratorResult:
    response: dict
    repl_vars_injected: list[str] = field(default_factory=list)
    compressed_tail: str = ""
    backend_payload: dict = field(default_factory=dict)  # for streaming passthrough
    stats: dict = field(default_factory=dict)

def build_synthetic_prompt(head: ChatMessage, compressed_tail: str,
                            repl_vars: list[str]) -> str:
    if not repl_vars:
        return head.content or ""
    return _SYNTHETIC_TEMPLATE.format(
        var_list=", ".join(repl_vars),
        compressed_tail=compressed_tail or "(none)",
        head_content=head.content or "",
    )

async def orchestrate(session_id: str, messages: list[ChatMessage],
                      sandbox: ReplSandbox, settings: Settings,
                      model: str = "local-llama") -> OrchestratorResult:
    payload = deconstruct(messages, settings.body_line_threshold,
                          settings.body_token_threshold)

    compressed_tail = ""
    if payload.tail:
        compressed_tail = await fold_history(
            payload.tail, settings.summarizer_model, settings.summarizer_max_tokens,
            api_base=settings.summarizer_api_base)

    repl_vars: list[str] = []
    for i, body_msg in enumerate(payload.body_messages):
        var_name = f"context_file_v{i + 1}"
        sandbox.inject(session_id, var_name, body_msg.content or "")
        repl_vars.append(var_name)

    synthetic_content = build_synthetic_prompt(payload.head, compressed_tail, repl_vars)
    backend_payload = {"model": model,
                       "messages": [{"role": "user", "content": synthetic_content}]}

    mem = HGMem(settings.db_path)
    await mem.init()
    constraints = await mem.get_all_constraints()
    if constraints:
        constraint_text = "\n".join(f"• {c['content']}" for c in constraints)
        system_msg = {"role": "system",
                      "content": f"[Constraints — do not violate]:\n{constraint_text}"}
        backend_payload["messages"] = [system_msg] + backend_payload["messages"]

    backend_payload["messages"] = _truncate_to_cap(
        backend_payload["messages"], settings.max_backend_context_tokens)
    _assembled_payload = dict(backend_payload)  # snapshot before RLM loop

    response = await forward_request(backend_payload, settings)

    # RLM loop: if LLM returns repl code blocks, execute and feed output back
    llm_text = (response.get("choices", [{}])[0]
                .get("message", {}).get("content", ""))
    blocks = extract_repl_blocks(llm_text)
    if blocks:
        ns = sandbox.get_namespace(session_id)
        outputs = []
        for block in blocks:
            res = execute_code(block, ns, timeout=settings.repl_timeout_seconds)
            if res.timed_out:
                outputs.append("ExecutionTimeoutError: exceeded time limit")
            else:
                outputs.append(res.stdout or res.stderr or "")
        followup = backend_payload["messages"] + [
            {"role": "assistant", "content": llm_text},
            {"role": "user", "content": "REPL output:\n" + "\n".join(outputs)
             + "\n\nProvide the final answer."},
        ]
        followup = _truncate_to_cap(followup, settings.max_backend_context_tokens)
        _assembled_payload = {"model": model, "messages": followup}
        response = await forward_request(
            {"model": model, "messages": followup}, settings)

    stats = {
        "session_id": session_id,
        "model": model,
        "input_msg_count": len(messages),
        "input_tokens": _count_msg_tokens([{"content": m.content or ""} for m in messages]),
        "body_offloaded": len(repl_vars),
        "tail_folded": len(payload.tail),
        "fold_produced": bool(compressed_tail),
        "repl_vars": repl_vars,
        "cap_tokens": settings.max_backend_context_tokens,
        "backend_tokens_sent": _count_msg_tokens(_assembled_payload.get("messages", [])),
        "rlm_blocks_executed": len(blocks) if blocks else 0,
    }
    return OrchestratorResult(response=response, repl_vars_injected=repl_vars,
                              compressed_tail=compressed_tail,
                              backend_payload=_assembled_payload,
                              stats=stats)
