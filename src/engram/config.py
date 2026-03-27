from __future__ import annotations
import os
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict, TomlConfigSettingsSource
from pydantic_settings.main import PydanticBaseSettingsSource


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="ENGRAM_", case_sensitive=False)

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
    max_backend_context_tokens: int = 8192  # hard cap on tokens sent to backend LLM
    summarizer_api_base: str = ""   # e.g. "http://localhost:8080/v1"; empty = litellm default
    summarizer_api_key: str = ""    # set to any non-empty string for local servers

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        # Priority: constructor kwargs > env vars > TOML file > built-in defaults
        toml_path = Path(os.environ.get("ENGRAM_CONFIG_FILE", "engram.toml"))
        if toml_path.exists():
            return (init_settings, env_settings,
                    TomlConfigSettingsSource(settings_cls, toml_file=toml_path))
        return (init_settings, env_settings)
