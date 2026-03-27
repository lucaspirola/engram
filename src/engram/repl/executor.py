from __future__ import annotations
import ctypes, io, re, sys, threading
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
        except SystemExit:
            pass  # raised by timeout cancellation via PyThreadState_SetAsyncExc
        except Exception as e:
            state["exception"] = repr(e)
        finally:
            sys.stdout, sys.stderr = old_out, old_err

    t = threading.Thread(target=_run, daemon=True)
    t.start()
    t.join(timeout=timeout)
    if t.is_alive():
        state["timed_out"] = True
        # Inject SystemExit into the timed-out thread to stop it from spinning
        ctypes.pythonapi.PyThreadState_SetAsyncExc(
            ctypes.c_ulong(t.ident), ctypes.py_object(SystemExit))
    return ExecutionResult(stdout=out.getvalue(), stderr=err.getvalue(),
                           timed_out=state["timed_out"], exception=state["exception"])
