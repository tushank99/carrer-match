from types import SimpleNamespace

import numpy as np
import pytest

from app import cache, embeddings, rerank
from app.retrieval import build_fts_query


def test_build_fts_query_sanitizes_and_dedupes():
    assert build_fts_query("C++ / Node.js & Python, Python!") == "c | node | js | python"
    assert build_fts_query("   !!!   ") == ""
    long_q = " ".join(f"skill{i}" for i in range(30))
    assert len(build_fts_query(long_q).split(" | ")) == 16


def test_gemini_embeddings_normalized(monkeypatch):
    monkeypatch.setattr(embeddings, "active_provider", lambda: "gemini")

    class FakeEmbeddingsAPI:
        def create(self, model: str, input: list[str], dimensions: int):
            assert dimensions == 384
            data = [
                SimpleNamespace(index=i, embedding=[float(i + 1)] * dimensions)
                for i in range(len(input))
            ]
            return SimpleNamespace(data=data)

    fake_client = SimpleNamespace(embeddings=FakeEmbeddingsAPI())
    monkeypatch.setattr(embeddings, "_gemini_client", lambda: fake_client)

    vecs = embeddings.embed_passages(["python fastapi", "react typescript"])
    assert vecs.shape == (2, 384)
    assert abs(float(np.linalg.norm(vecs[0])) - 1.0) < 1e-5
    qvec = embeddings.embed_query("python")
    assert qvec.shape == (384,)
    assert abs(float(np.linalg.norm(qvec)) - 1.0) < 1e-5


def test_lightweight_rerank_fallback(monkeypatch):
    monkeypatch.setattr(rerank, "_cross_encoder_available", lambda: False)
    scores = rerank.rerank_scores(
        "python fastapi postgresql",
        ["Senior Python FastAPI PostgreSQL engineer", "Marketing manager Excel"],
    )
    assert scores.shape == (2,)
    assert 0.0 <= scores[1] < scores[0] <= 1.0


@pytest.mark.asyncio
async def test_in_memory_cache_fallback_when_no_redis(monkeypatch):
    from app.config import get_settings

    monkeypatch.setenv("REDIS_URL", "")
    get_settings.cache_clear()
    try:
        v1 = await cache.get_index_version(None)
        k1 = cache.search_cache_key(v1, {"query": "backend"})
        await cache.set_cached_json(None, k1, {"results": [{"id": 1}]}, ttl_s=60)
        assert (await cache.get_cached_json(None, k1)) == {"results": [{"id": 1}]}

        v2 = await cache.bump_index_version(None)
        assert str(v2) != v1
        k2 = cache.search_cache_key(await cache.get_index_version(None), {"query": "backend"})
        assert await cache.get_cached_json(None, k2) is None

        await cache.mark_expired(None, [77], ttl_s=60)
        assert 77 in await cache.get_expired_ids(None)
    finally:
        get_settings.cache_clear()
