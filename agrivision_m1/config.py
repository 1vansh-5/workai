import os
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[1]
IS_VERCEL = os.getenv("VERCEL") == "1"
DEFAULT_DATABASE_URL = (
    "sqlite:////tmp/agrivision_ai.db"
    if IS_VERCEL
    else "sqlite:///./data/agrivision_ai.db"
)


class Settings(BaseSettings):
    app_name: str = "AgriVision Local AI"
    database_url: str = DEFAULT_DATABASE_URL
    # Local Ollama remains the default for local development. Hosted services
    # must explicitly set OLLAMA_BASE_URL to a reachable Ollama endpoint.
    ollama_base_url: str = "" if IS_VERCEL else "http://127.0.0.1:11434"
    # Direct Ollama Cloud API key. Keep server-side; never expose to the client.
    ollama_api_key: str = ""
    ollama_model: str = "llama3.2:3b"
    ollama_timeout_seconds: float = 120.0
    knowledge_file: str = str(ROOT / "data" / "knowledge.json")
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


@lru_cache(maxsize=1)
def get_settings():
    return Settings()


settings = get_settings()
