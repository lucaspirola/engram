from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="LOOP_", case_sensitive=False)

    proxy_port: int = 8888
    proxy_host: str = "0.0.0.0"
    backend_url: str = "http://localhost:8080"
    summarizer_model: str = "ollama/mistral"
    summarizer_max_tokens: int = 300
    body_token_threshold: int = 1000
    body_line_threshold: int = 50
    egress_token_limit: int = 1500
    repl_timeout_seconds: float = 5.0
    db_path: str = "hgmem.db"
    thought_streaming: bool = True
