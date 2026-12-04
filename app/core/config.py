"""App settings, read from environment variables or the .env file.

Missing required values fail at startup with a clear error, not later at runtime.
"""
from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

# Which model answers the agent's questions. Anything else fails at startup.
Provider = Literal["gemini", "ollama"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str
    redis_url: str
    gemini_api_key: str = ""
    # Cheap and fast model for simple jobs like picking 1 of 12 categories.
    # Model names change often: check Google AI Studio for the current Flash model.
    gemini_fast_model: str = "gemini-3.8-flash"
    # The agent: hosted Gemini, or a free local model through Ollama (no quota; data stays on the laptop).
    llm_provider: Provider = "gemini"
    ollama_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "qwen3.5:4b"  # download it first: ollama pull qwen3.5:4b


@lru_cache
def get_settings() -> Settings:
    return Settings()
