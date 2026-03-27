from __future__ import annotations
from dataclasses import dataclass, field
from engram.config import Settings
from engram.schemas import ChatMessage
from engram.deconstructor import deconstruct
from engram.history_fold import fold_history
from engram.repl.sandbox import ReplSandbox
from engram.repl.executor import extract_repl_blocks, execute_code
from engram.proxy import forward_request
from engram.memory.hgmem import HGMem
import engram.pipeline_log as _plog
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
                      model: str = "local-llama",
                      _dbg_turn: int = 0, _dbg_agent: str = "") -> OrchestratorResult:

    def _log(stage, label, desc, highlight, **data):
        _plog.log(stage, label, desc, highlight,
                  turn=_dbg_turn, agent=_dbg_agent, data=data)

    # ── Stage 1: RECEIVE ─────────────────────────────────────────────────────
    raw_tokens = _count_msg_tokens([{"content": m.content or ""} for m in messages])
    _log("receive", "ENGRAM receives request",
         f"{len(messages)} message(s) arrive from OpenCode ({raw_tokens} tokens total). "
         f"Session: {session_id}.",
         highlight="engram",
         message_count=len(messages),
         total_tokens=raw_tokens,
         session_id=session_id,
         model=model,
         messages=_plog._msg_previews([{"role": m.role, "content": m.content or ""}
                                        for m in messages]))

    # ── Stage 2: DECONSTRUCT ─────────────────────────────────────────────────
    payload = deconstruct(messages, settings.body_line_threshold,
                          settings.body_token_threshold)

    head_tokens = len(_TIKTOKEN_ENC.encode(payload.head.content or ""))
    tail_tokens = _count_msg_tokens([{"content": m.content or ""} for m in payload.tail])
    body_tokens = _count_msg_tokens([{"content": m.content or ""} for m in payload.body_messages])
    body_count = len(payload.body_messages)
    tail_count = len(payload.tail)

    body_decision = (
        f"{body_count} message(s) exceed the {settings.body_line_threshold}-line / "
        f"{settings.body_token_threshold}-token threshold → offloaded to REPL"
        if body_count else
        f"All messages are below threshold (body_line={settings.body_line_threshold}, "
        f"body_token={settings.body_token_threshold}) → no offload"
    )
    _log("deconstruct", "Deconstruct — split head / tail / body",
         f"Messages split into: HEAD (the latest user turn, {head_tokens} tokens), "
         f"TAIL ({tail_count} earlier messages, {tail_tokens} tokens), "
         f"BODY ({body_count} large messages, {body_tokens} tokens). {body_decision}.",
         highlight="deconstruct",
         head_tokens=head_tokens,
         head_preview=_plog._preview(payload.head.content or ""),
         tail_count=tail_count,
         tail_tokens=tail_tokens,
         body_count=body_count,
         body_tokens=body_tokens,
         body_decision=body_decision,
         body_line_threshold=settings.body_line_threshold,
         body_token_threshold=settings.body_token_threshold,
         tail_messages=_plog._msg_previews([{"role": m.role, "content": m.content or ""}
                                             for m in payload.tail]),
         body_messages=_plog._msg_previews([{"role": m.role, "content": m.content or ""}
                                             for m in payload.body_messages]))

    # ── Stage 3: FOLD HISTORY ────────────────────────────────────────────────
    compressed_tail = ""
    if payload.tail:
        _log("fold_start", "Fold History — summarising older turns",
             f"Tail has {tail_count} message(s) ({tail_tokens} tokens). "
             f"Sending to summariser model ({settings.summarizer_model}) "
             f"to produce a compressed summary (max {settings.summarizer_max_tokens} tokens).",
             highlight="fold",
             tail_count=tail_count,
             tail_tokens=tail_tokens,
             summarizer_model=settings.summarizer_model,
             max_tokens=settings.summarizer_max_tokens)

        compressed_tail = await fold_history(
            payload.tail, settings.summarizer_model, settings.summarizer_max_tokens,
            api_base=settings.summarizer_api_base,
            api_key=settings.summarizer_api_key)

        fold_tokens = len(_TIKTOKEN_ENC.encode(compressed_tail)) if compressed_tail else 0
        fold_ratio = round(tail_tokens / fold_tokens, 1) if fold_tokens else 0
        _log("fold_done", "Fold History — result",
             (f"Summary produced: {fold_tokens} tokens (compression ratio {fold_ratio}:1 — "
              f"{tail_tokens} → {fold_tokens} tokens). "
              f"Older turns are now replaced by this dense summary.")
             if compressed_tail else
             "Fold failed or returned empty — tail will pass through uncompressed (graceful degradation).",
             highlight="fold",
             fold_produced=bool(compressed_tail),
             input_tokens=tail_tokens,
             output_tokens=fold_tokens,
             compression_ratio=fold_ratio,
             summary_preview=_plog._preview(compressed_tail))
    else:
        _log("fold_skip", "Fold History — skipped",
             "No tail messages (this is the first turn or messages are short). "
             "History fold is not needed.",
             highlight="fold",
             reason="no tail messages")

    # ── Stage 4: REPL INJECT ─────────────────────────────────────────────────
    repl_vars: list[str] = []
    for i, body_msg in enumerate(payload.body_messages):
        var_name = f"context_file_v{i + 1}"
        sandbox.inject(session_id, var_name, body_msg.content or "")
        repl_vars.append(var_name)

    if repl_vars:
        _log("repl_inject", "REPL Inject — large messages stored in sandbox",
             f"{len(repl_vars)} large message(s) stored as Python variables "
             f"({', '.join(repl_vars)}) in the session REPL sandbox. "
             f"The synthetic prompt will reference these variables by name instead of "
             f"inlining the raw content — keeping the backend payload small.",
             highlight="repl",
             vars_injected=repl_vars,
             body_tokens_removed=body_tokens)
    else:
        _log("repl_skip", "REPL Inject — skipped",
             "No body messages to offload. All content fits within normal context.",
             highlight="repl",
             reason="no body messages")

    # ── Stage 5: BUILD BACKEND PAYLOAD ───────────────────────────────────────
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

    pre_cap_tokens = _count_msg_tokens(backend_payload["messages"])

    # ── Stage 6: CONTEXT CAP ─────────────────────────────────────────────────
    backend_payload["messages"] = _truncate_to_cap(
        backend_payload["messages"], settings.max_backend_context_tokens)
    post_cap_tokens = _count_msg_tokens(backend_payload["messages"])
    _assembled_payload = dict(backend_payload)  # snapshot before RLM loop

    truncated = pre_cap_tokens > post_cap_tokens
    _log("cap_check", "Context Cap — enforce token limit",
         (f"Payload ({pre_cap_tokens} tokens) exceeded the cap of "
          f"{settings.max_backend_context_tokens} tokens. "
          f"Oldest non-system messages dropped. Final payload: {post_cap_tokens} tokens.")
         if truncated else
         f"Payload ({post_cap_tokens} tokens) is within the cap of "
         f"{settings.max_backend_context_tokens} tokens. No truncation needed.",
         highlight="cap",
         tokens_before=pre_cap_tokens,
         tokens_after=post_cap_tokens,
         cap=settings.max_backend_context_tokens,
         truncated=truncated,
         messages_count=len(backend_payload["messages"]),
         messages=_plog._msg_previews(backend_payload["messages"]))

    # ── Stage 7: FORWARD TO LLM ──────────────────────────────────────────────
    _log("forward", "Forward — sending payload to LLM",
         f"Sending {len(backend_payload['messages'])} message(s) "
         f"({post_cap_tokens} tokens) to {model} at {settings.backend_url}.",
         highlight="llm",
         payload_tokens=post_cap_tokens,
         message_count=len(backend_payload["messages"]),
         model=model,
         backend_url=settings.backend_url)

    response = await forward_request(backend_payload, settings)

    llm_text = (response.get("choices", [{}])[0]
                .get("message", {}).get("content", ""))
    resp_tokens = len(_TIKTOKEN_ENC.encode(llm_text)) if llm_text else 0

    _log("response", "LLM Response received",
         f"LLM returned {resp_tokens} tokens. "
         f"Checking for ```repl code blocks that would trigger the RLM loop.",
         highlight="response",
         response_tokens=resp_tokens,
         response_preview=_plog._preview(llm_text),
         finish_reason=(response.get("choices", [{}])[0].get("finish_reason", "unknown")))

    # ── Stage 8: RLM LOOP ────────────────────────────────────────────────────
    blocks = extract_repl_blocks(llm_text)
    if blocks:
        _log("rlm_start", "RLM Loop — code blocks found, executing",
             f"LLM returned {len(blocks)} ```repl block(s). "
             f"Executing in the session REPL sandbox and feeding output back to LLM "
             f"for a second inference pass.",
             highlight="rlm",
             block_count=len(blocks),
             blocks=[_plog._preview(b, 200) for b in blocks])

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

        _log("rlm_forward", "RLM Loop — second inference with REPL output",
             f"REPL executed {len(blocks)} block(s). Output fed back to LLM for final answer.",
             highlight="rlm",
             outputs=[_plog._preview(o, 200) for o in outputs],
             followup_tokens=_count_msg_tokens(followup))

        response = await forward_request(
            {"model": model, "messages": followup}, settings)

        llm_text = (response.get("choices", [{}])[0]
                    .get("message", {}).get("content", ""))
        resp_tokens = len(_TIKTOKEN_ENC.encode(llm_text)) if llm_text else 0

        _log("rlm_done", "RLM Loop — final response",
             f"Second inference complete. Final response: {resp_tokens} tokens.",
             highlight="response",
             final_tokens=resp_tokens,
             final_preview=_plog._preview(llm_text))
    else:
        _log("rlm_skip", "RLM Loop — skipped",
             "No ```repl blocks in LLM response. Single inference pass is sufficient.",
             highlight="response",
             reason="no repl blocks in response")

    # ── Stage 9: RETURN ──────────────────────────────────────────────────────
    stats = {
        "session_id": session_id,
        "model": model,
        "input_msg_count": len(messages),
        "input_tokens": raw_tokens,
        "body_offloaded": len(repl_vars),
        "tail_folded": tail_count,
        "fold_produced": bool(compressed_tail),
        "repl_vars": repl_vars,
        "cap_tokens": settings.max_backend_context_tokens,
        "backend_tokens_sent": _count_msg_tokens(_assembled_payload.get("messages", [])),
        "rlm_blocks_executed": len(blocks) if blocks else 0,
    }

    _log("done", "ENGRAM returns response to OpenCode",
         f"Pipeline complete. Response ({resp_tokens} tokens) returned to OpenCode client. "
         f"Summary: {len(repl_vars)} body offload(s), "
         f"{'fold produced' if compressed_tail else 'no fold'}, "
         f"{len(blocks) if blocks else 0} RLM block(s) executed.",
         highlight="opencode",
         **stats)

    return OrchestratorResult(response=response, repl_vars_injected=repl_vars,
                              compressed_tail=compressed_tail,
                              backend_payload=_assembled_payload,
                              stats=stats)
