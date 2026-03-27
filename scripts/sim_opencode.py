#!/usr/bin/env python3
"""
ENGRAM Pipeline Simulation — mimics a real OpenCode multi-agent session.

Scenario: Router agent -> Coder agent creates FastAPI service -> Auth agent adds JWT.

Usage:
  python scripts/sim_opencode.py
  (sets ENGRAM_PIPELINE_LOG automatically; middleware must be running on :8888)
"""
from __future__ import annotations
import json
import os
import sys
import textwrap
from pathlib import Path

import httpx

# ── Config ────────────────────────────────────────────────────────────────────
MIDDLEWARE   = "http://localhost:8888"
MODEL        = "GLM-4.7-Flash-REAP-23B-A3B-UD-Q4_K_XL.gguf"
SESSION_ID   = "opencode-sim-001"
PIPELINE_LOG = "/tmp/engram_pipeline.jsonl"
REPORT_OUT   = Path(__file__).parent.parent / "engram_report.html"
TIMEOUT      = 120.0

os.environ.setdefault("ENGRAM_PIPELINE_LOG", PIPELINE_LOG)

# ── OpenCode system prompt (from opencode/internal/llm/prompt/coder.go) ──────
OPENCODE_SYSTEM = textwrap.dedent("""\
You are operating as and within the OpenCode CLI, a terminal-based agentic coding \
assistant. You are expected to be precise, safe, and helpful.

You can receive user prompts, project context, and files. Stream responses and emit \
function calls (shell commands, code edits). Apply patches, run commands, and manage \
user approvals. Work inside a sandboxed, git-backed workspace with rollback support.

You MUST adhere to the following criteria:
- Keep going until the user's query is completely resolved.
- Fix problems at the root cause rather than applying surface-level patches.
- Do NOT guess or make up an answer -- use tools to gather information.
- Keep changes minimal and focused on the task.
- You do not need to git commit; this is done automatically.

# Environment Info
Working directory: /home/user/project
Is directory a git repo: Yes
Platform: linux
Today's date: 2026-03-27

# Project Structure
/home/user/project/
+-- README.md
+-- src/
    +-- (empty -- new project)

# Available Tools
glob, grep, view, write, edit, bash, patch, ls, fetch, diagnostics, agent
""")

# ── Simulated large file contents (what a real view/write tool would return) ──
FASTAPI_MAIN_PY = textwrap.dedent("""\
from fastapi import FastAPI, HTTPException, Depends
from pydantic import BaseModel, EmailStr
from typing import Optional, List
import uuid

app = FastAPI(title="User Management Service", version="1.0.0")

# In-memory store (replace with database in production)
users_db: dict[str, dict] = {}


class UserCreate(BaseModel):
    username: str
    email: EmailStr
    full_name: Optional[str] = None
    password: str


class UserUpdate(BaseModel):
    email: Optional[EmailStr] = None
    full_name: Optional[str] = None
    password: Optional[str] = None


class UserResponse(BaseModel):
    id: str
    username: str
    email: str
    full_name: Optional[str] = None
    is_active: bool = True


class UserListResponse(BaseModel):
    users: List[UserResponse]
    total: int


def get_user_or_404(user_id: str) -> dict:
    if user_id not in users_db:
        raise HTTPException(status_code=404, detail=f"User {user_id} not found")
    return users_db[user_id]


@app.post("/users", response_model=UserResponse, status_code=201)
async def create_user(user: UserCreate):
    if any(u["username"] == user.username for u in users_db.values()):
        raise HTTPException(status_code=409, detail="Username already exists")
    if any(u["email"] == user.email for u in users_db.values()):
        raise HTTPException(status_code=409, detail="Email already registered")
    user_id = str(uuid.uuid4())
    user_dict = {
        "id": user_id,
        "username": user.username,
        "email": user.email,
        "full_name": user.full_name,
        "password_hash": f"hashed_{user.password}",
        "is_active": True,
    }
    users_db[user_id] = user_dict
    return UserResponse(**{k: v for k, v in user_dict.items() if k != "password_hash"})


@app.get("/users", response_model=UserListResponse)
async def list_users(skip: int = 0, limit: int = 100, active_only: bool = True):
    filtered = [u for u in users_db.values() if not active_only or u["is_active"]]
    page = filtered[skip: skip + limit]
    return UserListResponse(
        users=[UserResponse(**{k: v for k, v in u.items() if k != "password_hash"})
               for u in page],
        total=len(filtered),
    )


@app.get("/users/{user_id}", response_model=UserResponse)
async def get_user(user_id: str):
    user = get_user_or_404(user_id)
    return UserResponse(**{k: v for k, v in user.items() if k != "password_hash"})


@app.put("/users/{user_id}", response_model=UserResponse)
async def update_user(user_id: str, update: UserUpdate):
    user = get_user_or_404(user_id)
    if update.email is not None:
        user["email"] = update.email
    if update.full_name is not None:
        user["full_name"] = update.full_name
    if update.password is not None:
        user["password_hash"] = f"hashed_{update.password}"
    users_db[user_id] = user
    return UserResponse(**{k: v for k, v in user.items() if k != "password_hash"})


@app.delete("/users/{user_id}", status_code=204)
async def delete_user(user_id: str):
    get_user_or_404(user_id)
    users_db[user_id]["is_active"] = False


@app.get("/health")
async def health_check():
    return {"status": "ok", "users_count": len(users_db)}
""")

FASTAPI_WITH_JWT = FASTAPI_MAIN_PY + textwrap.dedent("""\

# -- JWT Authentication -------------------------------------------------------
from datetime import datetime, timedelta
from jose import JWTError, jwt
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from passlib.context import CryptContext

SECRET_KEY = "your-secret-key-change-in-production"
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 30

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="token")


class Token(BaseModel):
    access_token: str
    token_type: str


class TokenData(BaseModel):
    username: Optional[str] = None


def verify_password(plain_password: str, hashed_password: str) -> bool:
    return pwd_context.verify(plain_password, hashed_password)


def get_password_hash(password: str) -> str:
    return pwd_context.hash(password)


def create_access_token(data: dict, expires_delta: Optional[timedelta] = None) -> str:
    to_encode = data.copy()
    expire = datetime.utcnow() + (expires_delta or timedelta(minutes=15))
    to_encode.update({"exp": expire})
    return jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)


async def get_current_user(token: str = Depends(oauth2_scheme)) -> dict:
    credentials_exception = HTTPException(
        status_code=401,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        username: str = payload.get("sub")
        if username is None:
            raise credentials_exception
    except JWTError:
        raise credentials_exception
    user = next((u for u in users_db.values() if u["username"] == username), None)
    if user is None:
        raise credentials_exception
    return user


@app.post("/token", response_model=Token)
async def login(form_data: OAuth2PasswordRequestForm = Depends()):
    user = next((u for u in users_db.values() if u["username"] == form_data.username), None)
    if not user or not verify_password(form_data.password, user["password_hash"]):
        raise HTTPException(status_code=401, detail="Incorrect username or password")
    token = create_access_token({"sub": user["username"]},
                                 timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES))
    return {"access_token": token, "token_type": "bearer"}
""")


# ── HTTP helpers ───────────────────────────────────────────────────────────────

def post(messages: list[dict], turn: int, agent: str, extra: dict | None = None) -> dict:
    payload = {"model": MODEL, "messages": messages, **(extra or {})}
    debug_ctx = json.dumps({"turn": turn, "agent": agent})
    headers = {
        "x-session-id": SESSION_ID,
        "x-debug-context": debug_ctx,
        "Content-Type": "application/json",
    }
    print(f"\n[sim] Turn {turn} ({agent}) -- sending {len(messages)} messages ...", flush=True)
    r = httpx.post(f"{MIDDLEWARE}/v1/chat/completions",
                   json=payload, headers=headers, timeout=TIMEOUT)
    r.raise_for_status()
    stats = json.loads(r.headers.get("x-loop-stats", "{}"))
    text = (r.json().get("choices", [{}])[0].get("message", {}).get("content", "") or "")
    print(f"[sim]   ok  response: {len(text)} chars  stats={stats}", flush=True)
    return {"response_text": text, "stats": stats, "status": r.status_code}


# ── Build scenario messages ────────────────────────────────────────────────────

def build_turn1_messages() -> list[dict]:
    return [
        {"role": "system", "content": OPENCODE_SYSTEM},
        {"role": "user",
         "content": ("I need a FastAPI microservice with full user management: "
                     "create, read, update, delete users. "
                     "Start by creating src/main.py with all the endpoints.")},
    ]


def build_turn2_messages(turn1_response: str) -> list[dict]:
    return [
        {"role": "system",    "content": OPENCODE_SYSTEM},
        {"role": "user",      "content": ("I need a FastAPI microservice with full user "
                                          "management: create, read, update, delete users. "
                                          "Start by creating src/main.py with all the endpoints.")},
        {"role": "assistant", "content": turn1_response},
        # Simulated: assistant calls write tool
        {"role": "assistant", "content": None,
         "tool_calls": [{"id": "tc_write_001", "type": "function",
                         "function": {"name": "write",
                                      "arguments": json.dumps({
                                          "file_path": "/home/user/project/src/main.py",
                                          "content": FASTAPI_MAIN_PY})}}]},
        # Simulated: tool result - file written
        {"role": "tool",
         "content": "File written successfully: /home/user/project/src/main.py (112 lines)",
         "tool_call_id": "tc_write_001", "name": "write"},
        # Simulated: assistant calls view tool to confirm
        {"role": "assistant", "content": None,
         "tool_calls": [{"id": "tc_view_001", "type": "function",
                         "function": {"name": "view",
                                      "arguments": json.dumps({
                                          "file_path": "/home/user/project/src/main.py"})}}]},
        # Simulated: tool result - LARGE file content (triggers ENGRAM body offload)
        {"role": "tool",
         "content": FASTAPI_MAIN_PY,
         "tool_call_id": "tc_view_001", "name": "view"},
        # New user request
        {"role": "user",
         "content": ("Perfect. Now add JWT authentication. "
                     "All endpoints except GET /health should require a valid Bearer token. "
                     "Add a POST /token endpoint for login.")},
    ]


def build_turn3_messages(turn1_response: str, turn2_response: str) -> list[dict]:
    return [
        {"role": "system",    "content": OPENCODE_SYSTEM},
        # Turn 1 exchange
        {"role": "user",      "content": ("I need a FastAPI microservice with full user management.")},
        {"role": "assistant", "content": turn1_response},
        # Turn 2: tool calls and file creation
        {"role": "assistant", "content": None,
         "tool_calls": [{"id": "tc_write_001", "type": "function",
                         "function": {"name": "write",
                                      "arguments": '{"file_path": "src/main.py"}'}}]},
        {"role": "tool",      "content": "File written: src/main.py (112 lines)",
         "tool_call_id": "tc_write_001", "name": "write"},
        {"role": "user",      "content": "Add JWT authentication to all endpoints."},
        {"role": "assistant", "content": turn2_response},
        # Turn 2 continued: edit applied
        {"role": "assistant", "content": None,
         "tool_calls": [{"id": "tc_edit_001", "type": "function",
                         "function": {"name": "edit",
                                      "arguments": '{"file_path": "src/main.py"}'}}]},
        {"role": "tool",
         "content": ("Edit applied: added JWT imports, Token model, "
                     "create_access_token, get_current_user, /token endpoint. "
                     "Modified 8 existing endpoints to require authentication."),
         "tool_call_id": "tc_edit_001", "name": "edit"},
        # View the updated (larger) file -- another large body triggers offload again
        {"role": "assistant", "content": None,
         "tool_calls": [{"id": "tc_view_002", "type": "function",
                         "function": {"name": "view",
                                      "arguments": '{"file_path": "src/main.py"}'}}]},
        {"role": "tool",
         "content": FASTAPI_WITH_JWT,
         "tool_call_id": "tc_view_002", "name": "view"},
        # Turn 3 new request
        {"role": "user",
         "content": ("Great work! One more thing: add rate limiting to the POST /users "
                     "and POST /token endpoints (max 10 requests/minute per IP). "
                     "Use slowapi or a similar lightweight library.")},
    ]


# ── Main simulation ────────────────────────────────────────────────────────────

def run_simulation() -> list[dict]:
    Path(PIPELINE_LOG).write_text("")

    print("=" * 60)
    print("ENGRAM Pipeline Simulation -- OpenCode Multi-Agent Scenario")
    print("=" * 60)
    print(f"Middleware   : {MIDDLEWARE}")
    print(f"Model        : {MODEL}")
    print(f"Session      : {SESSION_ID}")
    print(f"Pipeline log : {PIPELINE_LOG}")
    print()

    results = []

    # Turn 1: Router/Planner (short, no file content)
    t1_msgs = build_turn1_messages()
    r1 = post(t1_msgs, turn=1, agent="router")
    results.append({"turn": 1, "agent": "router", "sent_messages": len(t1_msgs), **r1})

    # Turn 2: Coder (with large file in tool result)
    t2_msgs = build_turn2_messages(r1["response_text"])
    r2 = post(t2_msgs, turn=2, agent="coder")
    results.append({"turn": 2, "agent": "coder", "sent_messages": len(t2_msgs), **r2})

    # Turn 3: Auth specialist (long history triggers fold)
    t3_msgs = build_turn3_messages(r1["response_text"], r2["response_text"])
    r3 = post(t3_msgs, turn=3, agent="auth")
    results.append({"turn": 3, "agent": "auth", "sent_messages": len(t3_msgs), **r3})

    print("\n" + "=" * 60)
    print("Simulation complete.")
    for r in results:
        s = r["stats"]
        print(f"  Turn {r['turn']} ({r['agent']:8s}): "
              f"in={s.get('input_tokens', 0):5d}t  "
              f"sent={s.get('backend_tokens_sent', 0):5d}t  "
              f"offload={s.get('body_offloaded', 0)}  "
              f"fold={s.get('fold_produced', False)}")
    return results


# ── Load pipeline events ───────────────────────────────────────────────────────

def load_events() -> list[dict]:
    path = Path(PIPELINE_LOG)
    if not path.exists():
        return []
    events = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line:
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return events


# ── HTML Report Generator ─────────────────────────────────────────────────────

STAGE_COLORS = {
    "engram":      "#6366f1",
    "deconstruct": "#8b5cf6",
    "fold":        "#f59e0b",
    "repl":        "#10b981",
    "cap":         "#ef4444",
    "llm":         "#3b82f6",
    "response":    "#06b6d4",
    "rlm":         "#f97316",
    "opencode":    "#22c55e",
}

STAGE_ICONS = {
    "receive":     "inbox",
    "deconstruct": "scissors",
    "fold_start":  "refresh-cw",
    "fold_done":   "file-text",
    "fold_skip":   "skip-forward",
    "repl_inject": "upload",
    "repl_skip":   "skip-forward",
    "cap_check":   "target",
    "forward":     "send",
    "response":    "message-square",
    "rlm_start":   "cpu",
    "rlm_forward": "repeat",
    "rlm_done":    "check-circle",
    "rlm_skip":    "skip-forward",
    "done":        "flag",
}

AGENT_COLORS = {
    "router": "#f59e0b",
    "coder":  "#3b82f6",
    "auth":   "#10b981",
}


def _esc(s: object) -> str:
    return (str(s)
            .replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
            .replace('"', "&quot;")
            .replace("'", "&#39;"))


def _summary_rows(sim_results: list[dict]) -> str:
    rows = []
    for r in sim_results:
        s = r.get("stats", {})
        agent = r["agent"]
        color = AGENT_COLORS.get(agent, "#666")
        offload = s.get("body_offloaded", 0)
        rows.append(
            f'<tr>'
            f'<td><span class="turn-badge" style="background:{color}">'
            f'Turn {r["turn"]}</span></td>'
            f'<td>{_esc(agent.title())} Agent</td>'
            f'<td>{r.get("sent_messages", 0)}</td>'
            f'<td>{s.get("input_tokens", 0):,}</td>'
            f'<td>{s.get("backend_tokens_sent", 0):,}</td>'
            f'<td>{"Yes (" + str(offload) + ")" if offload else "No"}</td>'
            f'<td>{"Yes" if s.get("fold_produced") else "No"}</td>'
            f'<td>{s.get("rlm_blocks_executed", 0)}</td>'
            f'</tr>'
        )
    return "\n".join(rows)


def generate_html(events: list[dict], sim_results: list[dict]) -> str:
    steps_json      = json.dumps(events, ensure_ascii=False)
    agent_clr_json  = json.dumps(AGENT_COLORS)
    stage_clr_json  = json.dumps(STAGE_COLORS)
    stage_icon_json = json.dumps(STAGE_ICONS)
    total           = len(events)
    summary_rows    = _summary_rows(sim_results)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>ENGRAM Pipeline Report</title>
<style>
:root {{
  --bg:#0d1117;--bg2:#161b22;--bg3:#1c2128;--bg4:#21262d;
  --border:#30363d;--text:#e6edf3;--text2:#8b949e;--text3:#6e7681;
  --accent:#6366f1;--green:#22c55e;--red:#ef4444;--amber:#f59e0b;
  --blue:#3b82f6;--cyan:#06b6d4;
}}
*{{box-sizing:border-box;margin:0;padding:0}}
body{{background:var(--bg);color:var(--text);font-family:'Segoe UI',system-ui,sans-serif;min-height:100vh}}

.header{{background:linear-gradient(135deg,#1a1d3a 0%,#0d1117 100%);border-bottom:1px solid var(--border);padding:24px 40px}}
.header-top{{display:flex;align-items:center;gap:16px;margin-bottom:8px}}
.logo{{font-size:32px;font-weight:900;letter-spacing:4px;background:linear-gradient(135deg,#6366f1,#06b6d4);-webkit-background-clip:text;-webkit-text-fill-color:transparent}}
.tagline{{font-size:12px;color:var(--text2);font-style:italic}}
.scenario{{font-size:15px;color:var(--text);margin-bottom:4px}}
.meta{{font-size:12px;color:var(--text3)}}

.section{{padding:24px 40px;border-bottom:1px solid var(--border)}}
.section-title{{font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:1.5px;color:var(--text3);margin-bottom:14px}}

.summary-table{{width:100%;border-collapse:collapse;font-size:13px}}
.summary-table th{{background:var(--bg3);padding:8px 12px;text-align:left;color:var(--text2);font-weight:500;border-bottom:1px solid var(--border)}}
.summary-table td{{padding:8px 12px;border-bottom:1px solid var(--bg3)}}
.turn-badge{{display:inline-block;padding:2px 8px;border-radius:9999px;font-size:11px;font-weight:600;color:#fff}}

#pipeline-svg{{width:100%;height:110px}}

.stepper{{padding:24px 40px}}
.nav-row{{display:flex;align-items:center;gap:10px;margin-bottom:12px;flex-wrap:wrap}}
.nav-btn{{background:var(--bg3);border:1px solid var(--border);color:var(--text);padding:7px 14px;border-radius:6px;cursor:pointer;font-size:13px;transition:background .15s;white-space:nowrap}}
.nav-btn:hover{{background:var(--bg4)}}
.nav-btn:disabled{{opacity:.3;cursor:default}}
.step-counter{{flex:1;text-align:center;font-size:13px;color:var(--text2)}}
.kbd-hint{{font-size:11px;color:var(--text3)}}

.progress{{height:3px;background:var(--bg3);border-radius:2px;margin-bottom:20px;overflow:hidden}}
.progress-fill{{height:100%;background:linear-gradient(90deg,#6366f1,#06b6d4);transition:width .3s ease}}

.step-grid{{display:grid;grid-template-columns:1fr 1fr;gap:18px}}
.panel{{background:var(--bg2);border:1px solid var(--border);border-radius:10px;padding:20px}}

.stage-row{{display:flex;align-items:center;gap:8px;margin-bottom:10px;flex-wrap:wrap}}
.stage-badge{{padding:3px 9px;border-radius:5px;font-size:11px;font-weight:700;letter-spacing:.8px;text-transform:uppercase;color:#fff}}
.agent-badge{{padding:3px 8px;border-radius:4px;font-size:11px;color:#fff;font-weight:600}}
.step-icon{{width:24px;height:24px;flex-shrink:0}}
.step-label{{font-size:17px;font-weight:600;margin:6px 0 5px}}
.step-desc{{font-size:13px;color:var(--text2);line-height:1.65;margin-bottom:14px}}

.tok-flow{{display:flex;align-items:center;gap:10px;margin-bottom:14px}}
.tok-box{{background:var(--bg3);border:1px solid var(--border);border-radius:8px;padding:10px 14px;text-align:center;flex:1}}
.tok-lbl{{font-size:10px;text-transform:uppercase;letter-spacing:.8px;color:var(--text3)}}
.tok-val{{font-size:26px;font-weight:700;display:block;line-height:1.2}}
.tok-unit{{font-size:11px;color:var(--text2)}}
.tok-in .tok-val{{color:var(--amber)}}
.tok-out .tok-val{{color:var(--green)}}
.tok-arrow{{font-size:18px;color:var(--text3)}}

.decision{{border-radius:8px;padding:12px;border-left:3px solid;font-size:13px;line-height:1.5}}
.decision.ok{{background:rgba(34,197,94,.08);border-color:var(--green)}}
.decision.warn{{background:rgba(245,158,11,.08);border-color:var(--amber)}}
.decision.info{{background:rgba(99,102,241,.08);border-color:var(--accent)}}

.right-col{{display:flex;flex-direction:column;gap:12px}}
.metrics-tbl{{width:100%;border-collapse:collapse;font-size:12px}}
.metrics-tbl td{{padding:5px 8px;border-bottom:1px solid var(--bg3)}}
.metrics-tbl td:first-child{{color:var(--text2);width:50%}}
.metrics-tbl td:last-child{{font-family:'Consolas',monospace;color:var(--text)}}
.preview-wrap{{background:var(--bg2);border:1px solid var(--border);border-radius:10px;padding:16px;flex:1;display:flex;flex-direction:column}}
.preview-body{{font-family:'Consolas','Courier New',monospace;font-size:12px;color:var(--text2);white-space:pre-wrap;word-break:break-all;max-height:240px;overflow-y:auto;background:var(--bg);padding:10px;border-radius:6px;flex:1}}

/* SVG */
.pnode{{transition:opacity .3s}}
.pnode.dim{{opacity:.25}}

@media(max-width:860px){{
  .step-grid{{grid-template-columns:1fr}}
  .header,.section,.stepper{{padding:16px 20px}}
}}
</style>
</head>
<body>

<div class="header">
  <div class="header-top">
    <span class="logo">ENGRAM</span>
    <span class="tagline">ENGRAM Nested Graph for Recursive Agent Memory</span>
  </div>
  <div class="scenario">Pipeline Simulation — Multi-Agent: Router &#x2192; Coder &#x2192; Auth Feature</div>
  <div class="meta">Model: {_esc(MODEL)}&nbsp;&middot;&nbsp;Session: {_esc(SESSION_ID)}&nbsp;&middot;&nbsp;Date: 2026-03-27&nbsp;&middot;&nbsp;{total} pipeline events</div>
</div>

<div class="section">
  <div class="section-title">Simulation Summary</div>
  <table class="summary-table">
    <thead>
      <tr><th>Turn</th><th>Agent</th><th>Messages</th><th>Input tokens</th>
          <th>Backend tokens</th><th>Body offload</th><th>Fold history</th><th>RLM blocks</th></tr>
    </thead>
    <tbody id="summary-tbody">{summary_rows}</tbody>
  </table>
</div>

<div class="section">
  <div class="section-title">Pipeline Architecture &mdash; active stage highlighted per step</div>
  <svg id="pipeline-svg" viewBox="0 0 1100 105" preserveAspectRatio="xMidYMid meet">
    <defs>
      <marker id="arr" markerWidth="7" markerHeight="7" refX="5" refY="3" orient="auto">
        <path d="M0,0 L0,6 L7,3 z" fill="#30363d"/>
      </marker>
    </defs>
    <g id="pn-user" class="pnode">
      <rect x="4" y="32" width="80" height="38" rx="7" fill="#1c2128" stroke="#30363d" stroke-width="1.5"/>
      <text x="44" y="55" text-anchor="middle" fill="#8b949e" font-size="11" font-weight="600">USER</text>
    </g>
    <line x1="84" y1="51" x2="103" y2="51" stroke="#30363d" stroke-width="1.5" marker-end="url(#arr)"/>

    <g id="pn-opencode" class="pnode">
      <rect x="105" y="25" width="98" height="52" rx="7" fill="#1c2128" stroke="#30363d" stroke-width="1.5"/>
      <text x="154" y="48" text-anchor="middle" fill="#8b949e" font-size="11" font-weight="600">OPENCODE</text>
      <text x="154" y="63" text-anchor="middle" fill="#6e7681" font-size="9">simulation</text>
    </g>
    <line x1="203" y1="51" x2="222" y2="51" stroke="#30363d" stroke-width="1.5" marker-end="url(#arr)"/>

    <rect x="224" y="6" width="618" height="90" rx="9" fill="#161b22" stroke="#30363d" stroke-width="1.5"/>
    <text x="533" y="19" text-anchor="middle" fill="#6e7681" font-size="8" font-weight="700" letter-spacing="1.2">ENGRAM PIPELINE</text>

    <g id="pn-deconstruct" class="pnode">
      <rect x="232" y="24" width="82" height="60" rx="6" fill="#1c2128" stroke="#8b5cf6" stroke-width="1"/>
      <text x="273" y="50" text-anchor="middle" fill="#8b5cf6" font-size="10" font-weight="600">DECON-</text>
      <text x="273" y="62" text-anchor="middle" fill="#8b5cf6" font-size="10" font-weight="600">STRUCT</text>
      <text x="273" y="76" text-anchor="middle" fill="#6e7681" font-size="8">head/tail/body</text>
    </g>
    <line x1="314" y1="51" x2="326" y2="51" stroke="#30363d" stroke-width="1.5" marker-end="url(#arr)"/>

    <g id="pn-fold" class="pnode">
      <rect x="328" y="24" width="82" height="60" rx="6" fill="#1c2128" stroke="#f59e0b" stroke-width="1"/>
      <text x="369" y="50" text-anchor="middle" fill="#f59e0b" font-size="10" font-weight="600">FOLD</text>
      <text x="369" y="62" text-anchor="middle" fill="#f59e0b" font-size="10" font-weight="600">HISTORY</text>
      <text x="369" y="76" text-anchor="middle" fill="#6e7681" font-size="8">summarise tail</text>
    </g>
    <line x1="410" y1="51" x2="422" y2="51" stroke="#30363d" stroke-width="1.5" marker-end="url(#arr)"/>

    <g id="pn-repl" class="pnode">
      <rect x="424" y="24" width="82" height="60" rx="6" fill="#1c2128" stroke="#10b981" stroke-width="1"/>
      <text x="465" y="50" text-anchor="middle" fill="#10b981" font-size="10" font-weight="600">REPL</text>
      <text x="465" y="62" text-anchor="middle" fill="#10b981" font-size="10" font-weight="600">INJECT</text>
      <text x="465" y="76" text-anchor="middle" fill="#6e7681" font-size="8">offload bodies</text>
    </g>
    <line x1="506" y1="51" x2="518" y2="51" stroke="#30363d" stroke-width="1.5" marker-end="url(#arr)"/>

    <g id="pn-cap" class="pnode">
      <rect x="520" y="24" width="82" height="60" rx="6" fill="#1c2128" stroke="#ef4444" stroke-width="1"/>
      <text x="561" y="50" text-anchor="middle" fill="#ef4444" font-size="10" font-weight="600">CONTEXT</text>
      <text x="561" y="62" text-anchor="middle" fill="#ef4444" font-size="10" font-weight="600">CAP</text>
      <text x="561" y="76" text-anchor="middle" fill="#6e7681" font-size="8">enforce limit</text>
    </g>
    <line x1="602" y1="51" x2="614" y2="51" stroke="#30363d" stroke-width="1.5" marker-end="url(#arr)"/>

    <g id="pn-forward" class="pnode">
      <rect x="616" y="24" width="82" height="60" rx="6" fill="#1c2128" stroke="#6366f1" stroke-width="1"/>
      <text x="657" y="50" text-anchor="middle" fill="#6366f1" font-size="10" font-weight="600">FORWARD</text>
      <text x="657" y="62" text-anchor="middle" fill="#6366f1" font-size="10" font-weight="600">REQUEST</text>
      <text x="657" y="76" text-anchor="middle" fill="#6e7681" font-size="8">send to LLM</text>
    </g>
    <line x1="698" y1="51" x2="710" y2="51" stroke="#30363d" stroke-width="1.5" marker-end="url(#arr)"/>

    <g id="pn-rlm" class="pnode">
      <rect x="712" y="24" width="82" height="60" rx="6" fill="#1c2128" stroke="#f97316" stroke-width="1"/>
      <text x="753" y="50" text-anchor="middle" fill="#f97316" font-size="10" font-weight="600">RLM</text>
      <text x="753" y="62" text-anchor="middle" fill="#f97316" font-size="10" font-weight="600">LOOP</text>
      <text x="753" y="76" text-anchor="middle" fill="#6e7681" font-size="8">exec repl blocks</text>
    </g>
    <line x1="794" y1="51" x2="806" y2="51" stroke="#30363d" stroke-width="1.5" marker-end="url(#arr)"/>

    <g id="pn-llm" class="pnode">
      <rect x="845" y="24" width="88" height="55" rx="7" fill="#1c2128" stroke="#3b82f6" stroke-width="1.5"/>
      <text x="889" y="48" text-anchor="middle" fill="#3b82f6" font-size="11" font-weight="600">LOCAL LLM</text>
      <text x="889" y="63" text-anchor="middle" fill="#6e7681" font-size="9">:8080</text>
    </g>
    <line x1="808" y1="51" x2="843" y2="51" stroke="#30363d" stroke-width="1.5" marker-end="url(#arr)"/>

    <path d="M845,70 Q810,95 650,95 Q440,95 224,95 Q170,95 154,77"
          fill="none" stroke="#06b6d4" stroke-width="1.5" stroke-dasharray="4,3"
          marker-end="url(#arr)"/>
    <text x="530" y="103" text-anchor="middle" fill="#06b6d4" font-size="8">response</text>
  </svg>
</div>

<div class="stepper">
  <div class="section-title">Step-by-Step Pipeline Trace</div>

  <div class="nav-row">
    <button class="nav-btn" id="btn-first">&#x276E;&#x276E; First</button>
    <button class="nav-btn" id="btn-prev">&#x2190; Prev</button>
    <span class="step-counter" id="step-counter">Step 1 of {total}</span>
    <button class="nav-btn" id="btn-next">Next &#x2192;</button>
    <button class="nav-btn" id="btn-last">Last &#x276F;&#x276F;</button>
    <span class="kbd-hint">&#x2190;&#x2192; keys</span>
  </div>

  <div class="progress"><div class="progress-fill" id="pfill" style="width:0%"></div></div>

  <div class="step-grid">
    <div class="panel">
      <div class="stage-row">
        <svg class="step-icon" id="step-icon" viewBox="0 0 24 24" fill="none"
             stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
          <circle cx="12" cy="12" r="10"/>
        </svg>
        <span class="stage-badge" id="stage-badge">STAGE</span>
        <span class="agent-badge" id="agent-badge">Agent</span>
      </div>
      <div class="step-label" id="step-label">Loading&hellip;</div>
      <div class="step-desc"  id="step-desc"></div>

      <div class="tok-flow">
        <div class="tok-box tok-in">
          <div class="tok-lbl">Input tokens</div>
          <span class="tok-val" id="tok-in">&mdash;</span>
          <div class="tok-unit">received</div>
        </div>
        <div class="tok-arrow">&#x2192;</div>
        <div class="tok-box tok-out">
          <div class="tok-lbl">Output tokens</div>
          <span class="tok-val" id="tok-out">&mdash;</span>
          <div class="tok-unit">result</div>
        </div>
      </div>

      <div class="decision info" id="decision">
        <span id="decision-text">&mdash;</span>
      </div>
    </div>

    <div class="right-col">
      <div class="panel">
        <div class="section-title">Stage Metrics</div>
        <table class="metrics-tbl" id="metrics-tbl"></table>
      </div>
      <div class="preview-wrap panel">
        <div class="section-title">Content Preview</div>
        <div class="preview-body" id="preview-body">&mdash;</div>
      </div>
    </div>
  </div>
</div>

<script>
const STEPS      = {steps_json};
const AGENTCLR   = {agent_clr_json};
const STAGECLR   = {stage_clr_json};
const ICONS      = {stage_icon_json};

// SVG node ID -> highlight key mapping
const HLMAP = {{
  engram:      ["pn-deconstruct","pn-fold","pn-repl","pn-cap","pn-forward","pn-rlm"],
  deconstruct: ["pn-deconstruct"],
  fold:        ["pn-fold"],
  repl:        ["pn-repl"],
  cap:         ["pn-cap"],
  llm:         ["pn-llm","pn-forward"],
  response:    ["pn-llm"],
  rlm:         ["pn-rlm"],
  opencode:    ["pn-opencode"],
}};

// Feather-like SVG icon paths (subset)
const SVGPATHS = {{
  "inbox":        '<polyline points="22 12 16 12 14 15 10 15 8 12 2 12"/><path d="M5.45 5.11L2 12v6a2 2 0 002 2h16a2 2 0 002-2v-6l-3.45-6.89A2 2 0 0016.76 4H7.24a2 2 0 00-1.79 1.11z"/>',
  "scissors":     '<circle cx="6" cy="6" r="3"/><circle cx="6" cy="18" r="3"/><line x1="20" y1="4" x2="8.12" y2="15.88"/><line x1="14.47" y1="14.48" x2="20" y2="20"/><line x1="8.12" y1="8.12" x2="12" y2="12"/>',
  "refresh-cw":   '<polyline points="23 4 23 10 17 10"/><path d="M20.49 15a9 9 0 11-2.12-9.36L23 10"/>',
  "file-text":    '<path d="M14 2H6a2 2 0 00-2 2v16a2 2 0 002 2h12a2 2 0 002-2V8z"/><polyline points="14 2 14 8 20 8"/><line x1="16" y1="13" x2="8" y2="13"/><line x1="16" y1="17" x2="8" y2="17"/><polyline points="10 9 9 9 8 9"/>',
  "skip-forward": '<polygon points="5 4 15 12 5 20 5 4"/><line x1="19" y1="5" x2="19" y2="19"/>',
  "upload":       '<polyline points="16 16 12 12 8 16"/><line x1="12" y1="12" x2="12" y2="21"/><path d="M20.39 18.39A5 5 0 0018 9h-1.26A8 8 0 103 16.3"/>',
  "target":       '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>',
  "send":         '<line x1="22" y1="2" x2="11" y2="13"/><polygon points="22 2 15 22 11 13 2 9 22 2"/>',
  "message-square":'<path d="M21 15a2 2 0 01-2 2H7l-4 4V5a2 2 0 012-2h14a2 2 0 012 2z"/>',
  "cpu":          '<rect x="4" y="4" width="16" height="16" rx="2" ry="2"/><rect x="9" y="9" width="6" height="6"/><line x1="9" y1="1" x2="9" y2="4"/><line x1="15" y1="1" x2="15" y2="4"/><line x1="9" y1="20" x2="9" y2="23"/><line x1="15" y1="20" x2="15" y2="23"/><line x1="20" y1="9" x2="23" y2="9"/><line x1="20" y1="14" x2="23" y2="14"/><line x1="1" y1="9" x2="4" y2="9"/><line x1="1" y1="14" x2="4" y2="14"/>',
  "repeat":       '<polyline points="17 1 21 5 17 9"/><path d="M3 11V9a4 4 0 014-4h14"/><polyline points="7 23 3 19 7 15"/><path d="M21 13v2a4 4 0 01-4 4H3"/>',
  "check-circle": '<path d="M22 11.08V12a10 10 0 11-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/>',
  "flag":         '<path d="M4 15s1-1 4-1 5 2 8 2 4-1 4-1V3s-1 1-4 1-5-2-8-2-4 1-4 1z"/><line x1="4" y1="22" x2="4" y2="15"/>',
}};

function setIcon(stage) {{
  const key = ICONS[stage] || "cpu";
  const path = SVGPATHS[key] || SVGPATHS["cpu"];
  const el = document.getElementById("step-icon");
  el.setAttribute("viewBox","0 0 24 24");
  el.innerHTML = path;  // safe: our own constant strings, not user input
}}

let idx = 0;

function applyHighlight(hl) {{
  const allNodes = document.querySelectorAll(".pnode");
  allNodes.forEach(n => {{
    n.classList.remove("dim");
    const r = n.querySelector("rect");
    if (r) {{
      r.setAttribute("stroke-width","1");
      r.style.filter = "";
    }}
    n.classList.add("dim");
  }});
  // always keep user visible
  const userNode = document.getElementById("pn-user");
  if (userNode) userNode.classList.remove("dim");

  const targets = HLMAP[hl] || [];
  targets.forEach(id => {{
    const el = document.getElementById(id);
    if (!el) return;
    el.classList.remove("dim");
    const r = el.querySelector("rect");
    if (r) {{
      const c = STAGECLR[hl] || "#6366f1";
      r.setAttribute("stroke", c);
      r.setAttribute("stroke-width", "2.5");
      r.style.filter = "drop-shadow(0 0 5px " + c + ")";
    }}
  }});

  // opencode always visible if response or done
  if (hl === "opencode" || hl === "response" || hl === "done") {{
    const oc = document.getElementById("pn-opencode");
    if (oc) oc.classList.remove("dim");
  }}
}}

function buildPreviewText(step) {{
  const d = step.data || {{}};
  const lines = [];
  const addSection = (title, items) => {{
    if (!items || !items.length) return;
    lines.push("=== " + title + " ===");
    items.forEach(m => {{
      if (typeof m === "object" && m.role) {{
        lines.push("[" + m.role.toUpperCase() + "] " + (m.preview || "(empty)") +
                   " (" + (m.chars || 0) + " chars)");
      }} else {{
        lines.push(String(m));
      }}
    }});
    lines.push("");
  }};
  addSection("Messages", d.messages || d.messages_preview);
  if (d.head_preview)   {{ lines.push("=== HEAD (user request) ==="); lines.push(d.head_preview); lines.push(""); }}
  addSection("TAIL messages", d.tail_messages);
  addSection("BODY (offloaded)", d.body_messages);
  if (d.summary_preview)  {{ lines.push("=== Fold Summary ==="); lines.push(d.summary_preview); lines.push(""); }}
  if (d.response_preview) {{ lines.push("=== LLM Response ==="); lines.push(d.response_preview); lines.push(""); }}
  if (d.final_preview)    {{ lines.push("=== Final Response ==="); lines.push(d.final_preview); lines.push(""); }}
  addSection("REPL Blocks", d.blocks);
  addSection("REPL Outputs", d.outputs);
  return lines.join("\\n").trim() || "(no preview)";
}}

function buildMetricsRows(step) {{
  const d = step.data || {{}};
  const rows = [
    ["stage",     step.stage],
    ["turn",      "Turn " + step.turn + " \u2014 " + (step.agent || "?")],
    ["timestamp", new Date(step.ts * 1000).toLocaleTimeString()],
  ];
  const add = (k, v) => rows.push([k, v]);
  if ("total_tokens"      in d) add("total input tokens",         d.total_tokens.toLocaleString());
  if ("message_count"     in d) add("messages in payload",        d.message_count);
  if ("head_tokens"       in d) add("head tokens",                d.head_tokens.toLocaleString());
  if ("tail_count"        in d) add("tail messages",              d.tail_count);
  if ("tail_tokens"       in d) add("tail tokens",                d.tail_tokens.toLocaleString());
  if ("body_count"        in d) add("body messages (offloaded)",  d.body_count);
  if ("body_tokens"       in d) add("body tokens removed",        d.body_tokens.toLocaleString());
  if ("input_tokens"      in d && step.stage.startsWith("fold"))
                                 add("fold input tokens",          d.input_tokens.toLocaleString());
  if ("output_tokens"     in d) add("fold output tokens",         (d.output_tokens||0).toLocaleString());
  if ("compression_ratio" in d && d.compression_ratio)
                                 add("compression ratio",          d.compression_ratio + ":1");
  if ("vars_injected"     in d) add("REPL vars injected",         (d.vars_injected||[]).join(", ")||"none");
  if ("tokens_before"     in d) add("tokens before cap",          d.tokens_before.toLocaleString());
  if ("tokens_after"      in d) add("tokens after cap",           d.tokens_after.toLocaleString());
  if ("cap"               in d) add("cap limit",                  d.cap.toLocaleString());
  if ("truncated"         in d) add("truncated",                  d.truncated ? "YES" : "No");
  if ("payload_tokens"    in d) add("backend payload tokens",     d.payload_tokens.toLocaleString());
  if ("response_tokens"   in d) add("response tokens",            d.response_tokens.toLocaleString());
  if ("block_count"       in d) add("REPL blocks found",          d.block_count);
  if ("final_tokens"      in d) add("final response tokens",      d.final_tokens.toLocaleString());
  return rows;
}}

function render(i) {{
  idx = i;
  const step = STEPS[idx];
  const d    = step.data || {{}};

  // Progress
  const pct = STEPS.length > 1 ? (idx / (STEPS.length-1)) * 100 : 100;
  document.getElementById("pfill").style.width = pct + "%";
  document.getElementById("step-counter").textContent =
    "Step " + (idx+1) + " of " + STEPS.length +
    "  \u2014  Turn " + step.turn + " (" + (step.agent||"?") + ")";

  applyHighlight(step.highlight);
  setIcon(step.stage);

  const sc = STAGECLR[step.highlight] || "#6366f1";
  const ac = AGENTCLR[step.agent]     || "#666";
  const sb = document.getElementById("stage-badge");
  sb.textContent         = step.stage.toUpperCase().replace(/_/g," ");
  sb.style.background    = sc;
  const ab = document.getElementById("agent-badge");
  ab.textContent         = "Turn " + step.turn + " \u00b7 " + (step.agent||"?");
  ab.style.background    = ac;

  document.getElementById("step-label").textContent = step.label;
  document.getElementById("step-desc").textContent  = step.description;

  // Tokens
  const tokIn  = d.total_tokens  ?? d.input_tokens  ?? d.tokens_before ?? d.payload_tokens ?? null;
  const tokOut = d.tokens_after  ?? d.output_tokens ?? d.response_tokens ?? d.final_tokens  ?? null;
  document.getElementById("tok-in").textContent  = tokIn  !== null ? Number(tokIn).toLocaleString()  : "\u2014";
  document.getElementById("tok-out").textContent = tokOut !== null ? Number(tokOut).toLocaleString() : "\u2014";

  // Decision
  const decEl = document.getElementById("decision");
  const warn  = (d.truncated) || (d.body_count > 0) || (d.block_count > 0);
  decEl.className = "decision " + (warn ? "warn" : "ok");
  document.getElementById("decision-text").textContent =
    d.body_decision || d.reason || step.description.split(".")[0] + ".";

  // Metrics table (safe DOM creation, no innerHTML)
  const tbl  = document.getElementById("metrics-tbl");
  const rows = buildMetricsRows(step);
  while (tbl.firstChild) tbl.removeChild(tbl.firstChild);
  rows.forEach(([k, v]) => {{
    const tr = document.createElement("tr");
    const td1 = document.createElement("td"); td1.textContent = k;
    const td2 = document.createElement("td"); td2.textContent = v;
    tr.appendChild(td1); tr.appendChild(td2);
    tbl.appendChild(tr);
  }});

  // Preview (safe: textContent only)
  document.getElementById("preview-body").textContent = buildPreviewText(step);

  // Buttons
  document.getElementById("btn-first").disabled = idx === 0;
  document.getElementById("btn-prev").disabled  = idx === 0;
  document.getElementById("btn-next").disabled  = idx === STEPS.length-1;
  document.getElementById("btn-last").disabled  = idx === STEPS.length-1;
}}

document.getElementById("btn-first").addEventListener("click", () => render(0));
document.getElementById("btn-prev").addEventListener("click",  () => {{ if(idx>0) render(idx-1); }});
document.getElementById("btn-next").addEventListener("click",  () => {{ if(idx<STEPS.length-1) render(idx+1); }});
document.getElementById("btn-last").addEventListener("click",  () => render(STEPS.length-1));

document.addEventListener("keydown", e => {{
  if (e.key === "ArrowRight" || e.key === "ArrowDown") {{ if(idx<STEPS.length-1) render(idx+1); }}
  if (e.key === "ArrowLeft"  || e.key === "ArrowUp")   {{ if(idx>0)              render(idx-1); }}
}});

render(0);
</script>
</body>
</html>"""


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    try:
        r = httpx.get(f"{MIDDLEWARE}/v1/models", timeout=5)
        r.raise_for_status()
    except Exception as e:
        print(f"ERROR: middleware not reachable at {MIDDLEWARE}: {e}", file=sys.stderr)
        sys.exit(1)

    sim_results = run_simulation()
    events = load_events()
    print(f"\nLoaded {len(events)} pipeline events from {PIPELINE_LOG}")

    html = generate_html(events, sim_results)
    REPORT_OUT.write_text(html, encoding="utf-8")
    print(f"Report written to: {REPORT_OUT}")
    print(f"Open in browser:   file://{REPORT_OUT.resolve()}")
