"""Stage 2 — cross-encoder reranking (sentence-transformers, CPU). Only sees the top ~50 candidates."""
import logging
from functools import lru_cache

import numpy as np

from app.config import get_settings

log = logging.getLogger(__name__)


@lru_cache
def _model():
    import torch
    from sentence_transformers import CrossEncoder

    torch.set_num_threads(get_settings().torch_threads)

    name = get_settings().rerank_model
    log.info("loading reranker %s", name)
    return CrossEncoder(name, device="cpu", max_length=256)


def rerank_scores(query: str, docs: list[str]) -> np.ndarray:
    if not docs:
        return np.array([], dtype=np.float32)
    logits = _model().predict([(query, d) for d in docs], batch_size=32, convert_to_numpy=True, show_progress_bar=False)
    return (1 / (1 + np.exp(-logits))).astype(np.float32)  # sigmoid → [0, 1]
