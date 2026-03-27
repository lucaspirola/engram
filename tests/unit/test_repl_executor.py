from loop_middleware.repl.sandbox import ReplSandbox
from loop_middleware.repl.executor import execute_code, extract_repl_blocks

def test_extract_finds_repl_blocks():
    text = "```repl\nprint('hi')\n```"
    blocks = extract_repl_blocks(text)
    assert len(blocks) == 1 and "print" in blocks[0]

def test_extract_empty_returns_empty():
    assert extract_repl_blocks("no code") == []

def test_execute_captures_stdout():
    sb = ReplSandbox(); sb.create_session("t1")
    result = execute_code("print('hello proxy')", sb.get_namespace("t1"), timeout=2.0)
    assert result.stdout == "hello proxy\n"
    assert result.timed_out is False

def test_execute_timeout_fires():
    sb = ReplSandbox(); sb.create_session("t2")
    result = execute_code("while True: pass", sb.get_namespace("t2"), timeout=0.3)
    assert result.timed_out is True

def test_execute_reads_injected_variable():
    sb = ReplSandbox(); sb.create_session("t3")
    sb.inject("t3", "ctx", "AUTH=secret")
    result = execute_code("print(ctx)", sb.get_namespace("t3"), timeout=2.0)
    assert "AUTH=secret" in result.stdout
