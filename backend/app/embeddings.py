"""Embedding model wrapper (sentence-transformers / PyTorch, CPU). Loaded once per process."""
import hashlib
import logging
from functools import lru_cache

import numpy as np

from app.config import get_settings

log = logging.getLogger(__name__)


@lru_cache
def _model():
    from sentence_transformers import SentenceTransformer

    s = get_settings()
    log.info("loading embedding model %s", s.embed_model)
    m = SentenceTransformer(s.embed_model, device="cpu")
    m.max_seq_length = s.embed_max_tokens  # 256 tokens: title + skills + JD head; ~2x faster than 512
    return m


def embed_passages(texts: list[str]) -> np.ndarray:
    s = get_settings()
    return _model().encode(texts, batch_size=s.embed_batch_size, normalize_embeddings=True, show_progress_bar=False,
                           convert_to_numpy=True).astype(np.float32)


def embed_query(text: str) -> np.ndarray:
    s = get_settings()
    return _model().encode(s.query_instruction + text, normalize_embeddings=True, show_progress_bar=False,
                           convert_to_numpy=True).astype(np.float32)


def job_text(title: str, company: str, location: str | None, skills: list[str], description: str) -> str:
    s = get_settings()
    head = f"{title}\n{company} · {location or ''}\nSkills: {', '.join(skills)}\n"
    return head + description[: s.embed_max_chars]


def query_cache_key(text: str) -> str:
    return "qemb:" + get_settings().embed_model + ":" + hashlib.sha1(text.encode()).hexdigest()
