import os
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATABASE_URL = (
    "sqlite:////tmp/agrivision_ai.db"
    if os.getenv("VERCEL") == "1"
    else "sqlite:///./data/agrivision_ai.db"
)


class Settings(BaseSettings):
    app_name: str = "AgriVision Local AI"
    database_url: str = DEFAULT_DATABASE_URL
    # On Vercel, localhost is the serverless function itself, not the user computer.
    # Require an explicitly configured, network-reachable Ollama host there.
    ollama_base_url: str = "" if os.getenv("VERCEL") == "1" else "http://127.0.0.1:11434"
    # Server-side bearer token for Ollama Cloud or an authenticated Ollama gateway.
    ollama_api_key: str = ""
    ollama_model: str = "llama3.2:3b"
    ollama_timeout_seconds: float = 120.0
    knowledge_file: str = str(ROOT / "data" / "knowledge.json")
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


@lru_cache(maxsize=1)
def get_settings():
    return Settings()


settings = get_settings()
