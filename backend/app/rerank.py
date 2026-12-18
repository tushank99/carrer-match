"""Stage 2 — cross-encoder reranking when local PyTorch is available, or fast lexical fallback on slim hosts."""
import importlib
import importlib.util
import logging
import re
from functools import lru_cache

import numpy as np

from app.config import get_settings

log = logging.getLogger(__name__)
_TOK = re.compile(r"[a-z0-9+#.]+")


def _cross_encoder_available() -> bool:
    return get_settings().rerank_enabled and importlib.util.find_spec("sentence_transformers") is not None


@lru_cache
def _model():
    torch = importlib.import_module("torch")
    CrossEncoder = importlib.import_module("sentence_transformers").CrossEncoder

    s = get_settings()
    torch.set_num_threads(s.torch_threads)
    log.info("loading reranker %s", s.rerank_model)
    return CrossEncoder(s.rerank_model, device="cpu", max_length=s.rerank_max_length)


def _lightweight_scores(query: str, docs: list[str]) -> np.ndarray:
    q_toks = {t for t in _TOK.findall((query or "").lower()) if len(t) > 1}
    if not q_toks:
        return np.full(len(docs), 0.5, dtype=np.float32)
    out = []
    for doc in docs:
        d_toks = {t for t in _TOK.findall((doc or "").lower()) if len(t) > 1}
        coverage = len(q_toks & d_toks) / len(q_toks)
        out.append(1.0 / (1.0 + np.exp(-(coverage * 4.0 - 2.0))))
    return np.array(out, dtype=np.float32)


def rerank_scores(query: str, docs: list[str]) -> np.ndarray:
    if not docs:
        return np.array([], dtype=np.float32)
    if not _cross_encoder_available():
        return _lightweight_scores(query, docs)
    torch = importlib.import_module("torch")

    with torch.inference_mode():
        logits = _model().predict(
            [(query, d) for d in docs],
            batch_size=32,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
    return (1 / (1 + np.exp(-logits))).astype(np.float32)
