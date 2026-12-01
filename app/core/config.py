"""App settings, read from environment variables or the .env file.

Missing required values fail at startup with a clear error, not later at runtime.
"""
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str
    redis_url: str
    gemini_api_key: str = ""
    # Cheap and fast model for simple jobs like picking 1 of 12 categories.
    # Model names change often: check Google AI Studio for the current Flash model.
    gemini_fast_model: str = "gemini-3.8-flash"


@lru_cache
def get_settings() -> Settings:
    return Settings()
