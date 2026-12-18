"""Embedding wrapper supporting local SentenceTransformer (Docker/VM) or Gemini API (Render free tier)."""
import hashlib
import importlib
import importlib.util
import logging
import time
from functools import lru_cache

import numpy as np
from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential

from app.config import get_settings

log = logging.getLogger(__name__)


def active_provider() -> str:
    p = get_settings().embed_provider
    if p in ("gemini", "local"):
        return p
    return "local" if importlib.util.find_spec("sentence_transformers") is not None else "gemini"


@lru_cache
def _local_model():
    SentenceTransformer = importlib.import_module("sentence_transformers").SentenceTransformer

    s = get_settings()
    log.info("loading embedding model %s", s.embed_model)
    m = SentenceTransformer(s.embed_model, device="cpu")
    m.max_seq_length = s.embed_max_tokens
    return m


@lru_cache
def _gemini_client() -> OpenAI:
    s = get_settings()
    if not s.gemini_api_key:
        raise RuntimeError("GEMINI_API_KEY is required when embed_provider=gemini")
    return OpenAI(
        api_key=s.gemini_api_key,
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    )


def _l2_normalize(arr: np.ndarray) -> np.ndarray:
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return (arr / norm).astype(np.float32) if norm else arr.astype(np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return (arr / norms).astype(np.float32)


@retry(stop=stop_after_attempt(6), wait=wait_exponential(multiplier=2, min=2, max=30), reraise=True)
def _gemini_embed_batch(texts: list[str]) -> np.ndarray:
    s = get_settings()
    cleaned = [(t or " ")[: s.embed_max_chars * 2] for t in texts]
    resp = _gemini_client().embeddings.create(
        model=s.gemini_embed_model,
        input=cleaned,
        dimensions=s.embed_dim,
    )
    items = sorted(resp.data, key=lambda x: x.index) if all(d.index is not None for d in resp.data) else resp.data
    vecs = np.array([d.embedding for d in items], dtype=np.float32)
    return _l2_normalize(vecs)


def embed_passages(texts: list[str]) -> np.ndarray:
    if not texts:
        return np.empty((0, get_settings().embed_dim), dtype=np.float32)
    s = get_settings()
    if active_provider() == "local":
        return _local_model().encode(
            texts,
            batch_size=s.embed_batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        ).astype(np.float32)
    chunks = []
    for i in range(0, len(texts), 32):
        chunks.append(_gemini_embed_batch(texts[i : i + 32]))
        if i + 32 < len(texts):
            time.sleep(1.5)
    return np.vstack(chunks).astype(np.float32)


def embed_query(text: str) -> np.ndarray:
    s = get_settings()
    if active_provider() == "local":
        return _local_model().encode(
            s.query_instruction + text,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        ).astype(np.float32)
    return _gemini_embed_batch([text])[0]


def job_text(title: str, company: str, location: str | None, skills: list[str], description: str) -> str:
    s = get_settings()
    head = f"{title}\n{company} · {location or ''}\nSkills: {', '.join(skills)}\n"
    return head + description[: s.embed_max_chars]


def query_cache_key(text: str) -> str:
    s = get_settings()
    prov = active_provider()
    model = s.embed_model if prov == "local" else s.gemini_embed_model
    return f"qemb:{prov}:{model}:{hashlib.sha1(text.encode()).hexdigest()}"
