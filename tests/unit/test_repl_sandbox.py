import pytest
from loop_middleware.repl.sandbox import ReplSandbox

def test_create_and_get():
    sb = ReplSandbox()
    sb.create_session("s1")
    assert "s1" in sb._sessions

def test_inject_variable():
    sb = ReplSandbox()
    sb.create_session("s1")
    sb.inject("s1", "ctx", "hello")
    assert sb.get_namespace("s1")["ctx"] == "hello"

def test_unknown_session_raises():
    with pytest.raises(KeyError):
        ReplSandbox().get_namespace("x")

def test_sessions_are_isolated():
    sb = ReplSandbox()
    sb.create_session("a"); sb.create_session("b")
    sb.inject("a", "x", 1); sb.inject("b", "x", 2)
    assert sb.get_namespace("a")["x"] == 1
    assert sb.get_namespace("b")["x"] == 2
