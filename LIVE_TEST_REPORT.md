# Loop Middleware — Live E2E Test Report

Generated: 2026-03-27

---

## 1. Environment

| Parameter | Value |
|-----------|-------|
| Middleware URL | `http://localhost:8888` |
| Backend LLM URL | `http://localhost:8080/v1` |
| Model ID | `GLM-4.7-Flash-REAP-23B-A3B-UD-Q4_K_XL.gguf` |
| Summarizer model | `openai/GLM-4.7-Flash-REAP-23B-A3B-UD-Q4_K_XL.gguf` |
| Summarizer API base | `http://localhost:8080/v1` |
| Context cap | 8192 tokens |

---

## 2. Existing Suite (80 tests — unit + integration)

All 80 pre-existing tests pass.

| Suite | Tests | Pass | Fail |
|-------|-------|------|------|
| `tests/unit/` | 42 | 42 | 0 |
| `tests/integration/` | 38 | 38 | 0 |
| **Total** | **80** | **80** | **0** |

Notable new unit tests added in this session:

| Test | Result |
|------|--------|
| `test_fold_history_graceful_on_litellm_failure` | PASS |
| `test_fold_history_passes_api_base` | PASS |

---

## 3. Live E2E Suite (10 tests)

All 10 live tests pass against the real middleware + LLM stack.

| # | Test | Result | X-Loop-Stats highlights |
|---|------|--------|-------------------------|
| 1 | `test_live_models_endpoint` | PASS | — |
| 2 | `test_live_simple_completion` | PASS | `backend_tokens_sent=3`, `rlm_blocks_executed=0` |
| 3 | `test_live_stats_header_present` | PASS | All required keys present |
| 4 | `test_live_body_offloading` | PASS | `body_offloaded=1`, `repl_vars=["context_file_v1"]` |
| 5 | `test_live_streaming_chunks` | PASS | SSE `text/event-stream`, `[DONE]` terminator confirmed |
| 6 | `test_live_multi_turn_fold` | PASS | `tail_folded>0`, fold gracefully used real LLM |
| 7 | `test_live_context_cap_respected` | PASS | `backend_tokens_sent <= 8192` enforced |
| 8 | `test_live_session_persistence` | PASS | Request 1: `body_offloaded=1`; Request 2: `body_offloaded=0` |
| 9 | `test_live_model_name_forwarded` | PASS | `model=GLM-4.7-Flash-...` matches request |
| 10 | `test_live_system_prompt_not_offloaded` | PASS | `body_offloaded=0` for 80-line system prompt |

**Grand total: 90/90 tests pass.**

---

## 4. Pipeline Observations

### Sample X-Loop-Stats (simple "Say PONG" request)

```json
{
  "session_id": "default",
  "model": "GLM-4.7-Flash-REAP-23B-A3B-UD-Q4_K_XL.gguf",
  "input_msg_count": 1,
  "input_tokens": 3,
  "body_offloaded": 0,
  "tail_folded": 0,
  "fold_produced": false,
  "repl_vars": [],
  "cap_tokens": 8192,
  "backend_tokens_sent": 3,
  "rlm_blocks_executed": 0
}
```

### Key findings

- **REPL offloading works end-to-end.** Messages with ≥50 lines are detected, stored in a sandboxed Python namespace, and replaced with a synthetic prompt referencing the variable name. The backend never sees the raw large content.

- **Session namespaces persist.** A second request in the same session does not re-offload already-stored variables (`body_offloaded=0`), confirming the REPL sandbox survives across HTTP requests within a process.

- **System messages are never offloaded.** An 80-line system prompt passes through unmodified (`body_offloaded=0`), preserving all instruction context for the model.

- **Context cap enforced.** Token count in backend payloads stays at or below `cap_tokens=8192` regardless of input size.

- **fold_history uses the local LLM.** Multi-turn requests trigger `fold_history` against `http://localhost:8080/v1` using `openai/GLM-4.7-...`. Graceful fallback (return `""`) fires if the call fails, so no multi-turn request can produce a 500 due to summarizer failure.

- **Streaming works.** `stream=True` returns `text/event-stream` with valid SSE `data:` lines and a `data: [DONE]` terminator. The `X-Loop-Stats` header is also present on streaming responses.

- **The model has reasoning_content.** GLM-4.7-Flash includes a `reasoning_content` field in its responses alongside the final `content`. This passes through the proxy transparently.

---

## 5. Issues Found and Fixed

| Issue | Root Cause | Fix |
|-------|-----------|-----|
| 500 on any multi-turn request | `summarizer_model = "ollama/mistral"` with Ollama not running; unhandled exception in `fold_history` | Added `try/except` in `fold_history` → returns `""` on failure; updated `middleware.toml` to use local LLM |
| `summarizer_api_base` not configurable | Setting not defined in `config.py` | Added `summarizer_api_base: str = ""` to `Settings` |
| No per-request pipeline visibility | `OrchestratorResult` had no stats | Added `stats` dict field; populated in `orchestrate()`; exposed as `X-Loop-Stats` response header |
| `test_growing_history_triggers_fold` broken | Mock `mock_fold` didn't accept new `api_base` kwarg | Updated mock signature to `mock_fold(tail, model, max_tok, api_base="")` |
