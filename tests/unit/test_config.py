from loop_middleware.config import Settings

def test_default_port():
    assert Settings().proxy_port == 8888

def test_default_backend_url():
    assert Settings().backend_url == "http://localhost:8080"

def test_body_token_threshold():
    assert Settings().body_token_threshold == 1000

def test_egress_token_limit():
    assert Settings().egress_token_limit == 1500

def test_env_override(monkeypatch):
    monkeypatch.setenv("LOOP_PROXY_PORT", "9999")
    assert Settings().proxy_port == 9999
