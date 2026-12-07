from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict
ROOT=Path(__file__).resolve().parents[1]
class Settings(BaseSettings):
 app_name:str="AgriVision Local AI"
 database_url:str="sqlite:///./data/agrivision_ai.db"
 ollama_base_url:str="http://127.0.0.1:11434"
 ollama_model:str="llama3.2:3b"
 ollama_timeout_seconds:float=120.0
 knowledge_file:str=str(ROOT/"data"/"knowledge.json")
 model_config=SettingsConfigDict(env_file=".env",extra="ignore")
@lru_cache(maxsize=1)
def get_settings(): return Settings()
settings=get_settings()
