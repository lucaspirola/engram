from loop_middleware.body_detector import is_body, BodyDetection

SHORT = "Refactor the auth module."
LONG_CODE = "\n".join([f"x = {i}" for i in range(80)])  # 80 lines

def test_short_text_not_body():
    assert is_body(SHORT, 50, 1000).flagged is False

def test_long_code_flagged_by_lines():
    result = is_body(LONG_CODE, 50, 1000)
    assert result.flagged is True
    assert "line" in result.reason.lower()

def test_tool_role_never_flagged():
    assert is_body(LONG_CODE, 50, 1000, role="tool").flagged is False

def test_returns_body_detection_type():
    result = is_body(SHORT, 50, 1000)
    assert isinstance(result, BodyDetection)
    assert hasattr(result, "token_count")

def test_system_role_never_flagged():
    long_system = "\n".join(["instruction"] * 80)  # 80 lines — over threshold
    assert is_body(long_system, 50, 1000, role="system").flagged is False
