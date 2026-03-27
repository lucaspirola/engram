from loop_middleware.deconstructor import deconstruct, DeconstructedPayload
from loop_middleware.schemas import ChatMessage

def msgs(*pairs):
    return [ChatMessage(role=r, content=c) for r, c in pairs]

BIG = "\n".join([f"def f_{i}(): pass" for i in range(70)])

def test_head_is_last_message():
    result = deconstruct(msgs(("system", "Be helpful"), ("user", "fix it")), 50, 1000)
    assert result.head.content == "fix it"

def test_body_separated_from_tail():
    result = deconstruct(msgs(("system", "Be helpful"), ("user", BIG), ("user", "fix it")), 50, 1000)
    assert len(result.body_messages) == 1
    assert len(result.tail) == 1
    assert result.tail[0].content == "Be helpful"

def test_no_body_all_goes_to_tail():
    result = deconstruct(msgs(("system", "s"), ("user", "a"), ("user", "b")), 50, 1000)
    assert len(result.tail) == 2
    assert len(result.body_messages) == 0

def test_single_message():
    result = deconstruct(msgs(("user", "hello")), 50, 1000)
    assert result.tail == [] and result.body_messages == []
