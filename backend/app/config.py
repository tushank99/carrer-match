from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql://careermatch:careermatch@db:5432/careermatch"
    redis_url: str = ""
    log_level: str = "INFO"

    embed_provider: Literal["auto", "gemini", "local"] = "auto"
    embed_model: str = "BAAI/bge-small-en-v1.5"
    gemini_embed_model: str = "gemini-embedding-001"
    embed_dim: int = 384
    embed_batch_size: int = 32
    embed_max_chars: int = 1000
    embed_max_tokens: int = 256
    query_instruction: str = "Represent this sentence for searching relevant passages: "

    companies_file: Path = Path("/data/companies.yaml")
    http_concurrency: int = 8
    http_timeout_s: float = 30.0
    user_agent: str = "careermatch-ingest/0.1"

    mass_expiry_guard_ratio: float = 0.2

    search_backend: Literal["auto", "paradedb", "fts"] = "auto"
    retrieval_k: int = 200
    rrf_k: int = 60
    hnsw_ef_search: int = 200

    rerank_enabled: bool = True
    rerank_model: str = "cross-encoder/ms-marco-TinyBERT-L-2-v2"
    rerank_k: int = 30
    rerank_max_length: int = 256
    torch_threads: int = 8

    search_cache_ttl_s: int = 300
    recs_cache_ttl_s: int = 300

    groq_api_key: str = ""
    gemini_api_key: str = ""
    groq_model: str = "openai/gpt-oss-120b"
    groq_fast_model: str = "openai/gpt-oss-20b"
    gemini_model: str = "gemini-flash-latest"

    allowed_origins: str = ""
    trust_proxy: bool = True
    llm_daily_request_limit: int = 500
    max_concurrent_uploads: int = 2


@lru_cache
def get_settings() -> Settings:
    return Settings()
