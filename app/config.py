"""Application configuration loaded from environment variables and .env."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Validated runtime settings for Gemini, Tavily, and agent limits."""

    gemini_api_key: str = ""
    tavily_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash"
    max_tool_calls: int = 10
    max_retries: int = 3

    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore",
        case_sensitive=False,
    )


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
