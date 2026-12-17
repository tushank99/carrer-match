from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql://careermatch:careermatch@localhost:5433/careermatch"
    redis_url: str = "redis://localhost:6380/0"
    log_level: str = "INFO"

    embed_model: str = "BAAI/bge-small-en-v1.5"
    embed_dim: int = 384
    embed_batch_size: int = 32
    embed_max_chars: int = 1000
    embed_max_tokens: int = 256
    query_instruction: str = "Represent this sentence for searching relevant passages: "

    companies_file: Path = Path("/data/companies.yaml")
    http_concurrency: int = 8
    http_timeout_s: float = 30.0
    user_agent: str = "careermatch-ingest/0.1"

    # Expiry policy
    mass_expiry_guard_ratio: float = 0.2  # skip board expiry if fetched < 20% of live (and live > 20)

    # Retrieval
    retrieval_k: int = 200
    rrf_k: int = 60
    hnsw_ef_search: int = 200

    rerank_model: str = "cross-encoder/ms-marco-TinyBERT-L-2-v2"  # fast; MiniLM-L-6-v2 is better but ~5x slower
    rerank_k: int = 30
    rerank_max_length: int = 256
    torch_threads: int = 8

    # Redis caching
    search_cache_ttl_s: int = 300
    recs_cache_ttl_s: int = 300

    groq_api_key: str = ""
    gemini_api_key: str = ""
    groq_model: str = "openai/gpt-oss-120b"
    groq_fast_model: str = "openai/gpt-oss-20b"
    gemini_model: str = "gemini-flash-latest"

    # Protection (public deployment)
    allowed_origins: str = "http://localhost:5173,http://127.0.0.1:5173"  # comma-separated; same-origin needs none
    trust_proxy: bool = False             # true behind Caddy: client IP from X-Forwarded-For
    llm_daily_request_limit: int = 500    # global cap on LLM-backed requests per UTC day


@lru_cache
def get_settings() -> Settings:
    return Settings()
