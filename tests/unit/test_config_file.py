from loop_middleware.config import Settings


def test_default_max_backend_context_tokens():
    assert Settings().max_backend_context_tokens == 8192


def test_toml_loaded_when_present(monkeypatch, tmp_path):
    toml = tmp_path / "middleware.toml"
    toml.write_text("max_backend_context_tokens = 4096\n")
    monkeypatch.setenv("LOOP_CONFIG_FILE", str(toml))
    assert Settings().max_backend_context_tokens == 4096


def test_toml_values_override_defaults(monkeypatch, tmp_path):
    toml = tmp_path / "middleware.toml"
    toml.write_text("proxy_port = 9191\n")
    monkeypatch.setenv("LOOP_CONFIG_FILE", str(toml))
    assert Settings().proxy_port == 9191


def test_env_var_overrides_toml(monkeypatch, tmp_path):
    toml = tmp_path / "middleware.toml"
    toml.write_text("max_backend_context_tokens = 4096\n")
    monkeypatch.setenv("LOOP_CONFIG_FILE", str(toml))
    monkeypatch.setenv("LOOP_MAX_BACKEND_CONTEXT_TOKENS", "2048")
    assert Settings().max_backend_context_tokens == 2048
