from __future__ import annotations
import io, re, sys, threading
from dataclasses import dataclass

_REPL_BLOCK_RE = re.compile(r"```repl\n(.*?)```", re.DOTALL)

@dataclass
class ExecutionResult:
    stdout: str
    stderr: str
    timed_out: bool
    exception: str | None = None

def extract_repl_blocks(text: str) -> list[str]:
    return [m.group(1) for m in _REPL_BLOCK_RE.finditer(text)]

def execute_code(code: str, namespace: dict, timeout: float) -> ExecutionResult:
    """Run LLM-generated Python code in an isolated namespace dict with wall-clock timeout."""
    out, err = io.StringIO(), io.StringIO()
    state: dict = {"timed_out": False, "exception": None}

    def _run():
        old_out, old_err = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = out, err
        try:
            # Python built-in eval of compiled bytecode in isolated namespace
            compiled = compile(code, "<repl>", "exec")
            eval(compiled, namespace)
        except Exception as e:
            state["exception"] = repr(e)
        finally:
            sys.stdout, sys.stderr = old_out, old_err

    t = threading.Thread(target=_run, daemon=True)
    t.start()
    t.join(timeout=timeout)
    if t.is_alive():
        state["timed_out"] = True
    return ExecutionResult(stdout=out.getvalue(), stderr=err.getvalue(),
                           timed_out=state["timed_out"], exception=state["exception"])
