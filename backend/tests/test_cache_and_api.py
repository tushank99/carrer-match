from contextlib import asynccontextmanager
from datetime import UTC, datetime

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import api_v1, cache, main, recommend, security
from app.retrieval import Hit, RetrievalResult


class FakeRedis:
    def __init__(self):
        self.kv: dict[str, bytes | str] = {}

    async def get(self, key: str):
        return self.kv.get(key)

    async def set(self, key: str, value, ex: int | None = None):
        self.kv[key] = value if isinstance(value, (bytes, bytearray)) else str(value).encode()

    async def incr(self, key: str) -> int:
        cur = int(self.kv.get(key, b"0"))
        cur += 1
        self.kv[key] = str(cur).encode()
        return cur

    async def sadd(self, key: str, *members: str):
        s = self.kv.setdefault(key, set())
        assert isinstance(s, set)
        s.update(members)

    async def smembers(self, key: str):
        return self.kv.get(key, set())

    async def expire(self, key: str, ttl: int, nx: bool = False):
        return True

    def pipeline(self):
        return _FakePipe(self)

    async def ping(self):
        return True

    async def aclose(self):
        return None


class _FakePipe:
    def __init__(self, r: FakeRedis):
        self.r = r
        self.ops = []

    def incr(self, key: str):
        self.ops.append(("incr", key))

    def expire(self, key: str, ttl: int, nx: bool = False):
        self.ops.append(("expire", key))

    async def execute(self):
        out = []
        for op, key in self.ops:
            if op == "incr":
                out.append(await self.r.incr(key))
            else:
                out.append(True)
        return out


@pytest.mark.asyncio
async def test_cache_version_invalidation():
    r = FakeRedis()
    v1 = await cache.get_index_version(r)
    k1 = cache.search_cache_key(v1, {"query": "python backend"})
    await cache.set_cached_json(r, k1, {"results": [{"id": 1}], "candidates": 1, "timings_ms": {"total": 10.0}})
    assert await cache.get_cached_json(r, k1) is not None

    new_v = await cache.bump_index_version(r)
    assert new_v == 1
    k2 = cache.search_cache_key(await cache.get_index_version(r), {"query": "python backend"})
    assert k2 != k1
    assert await cache.get_cached_json(r, k2) is None

    await cache.mark_expired(r, [42, 99])
    assert await cache.get_expired_ids(r) == {42, 99}


def test_search_and_saved_endpoints_with_cache_invalidation(monkeypatch):
    fake_redis = FakeRedis()
    token = "test-secret-token"
    user_id = "00000000-0000-0000-0000-000000000001"
    saved_db: list[dict] = [
        {
            "id": 42,
            "title": "Backend Engineer",
            "company": "Razorpay",
            "location": "Bengaluru",
            "country": "IN",
            "work_mode": "hybrid",
            "seniority": "mid",
            "skills": ["python", "fastapi"],
            "url": "https://example.com/jobs/42",
            "posted_at": datetime.now(UTC),
            "snippet": "Build APIs in Python",
            "saved_at": datetime.now(UTC),
        }
    ]
    retrieve_calls = {"n": 0}

    class FakeCursor:
        def __init__(self, rows=None):
            self._rows = rows or []

        async def fetchall(self):
            return self._rows

        async def fetchone(self):
            return self._rows[0] if self._rows else None

        async def executemany(self, *args, **kwargs):
            return None

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

    class FakeConn:
        async def execute(self, sql: str, params=()):
            s = " ".join(sql.split()).lower()
            if "select token_hash from users" in s:
                return FakeCursor([{"token_hash": security.hash_token(token)}])
            if "select id, name, profile" in s:
                return FakeCursor([{
                    "id": user_id,
                    "name": "Priya",
                    "profile": {"headline": "Python Engineer", "target_roles": ["Backend Engineer"],
                                "skills": ["python"], "years_experience": 2, "seniority": "mid",
                                "preferred_locations": [], "summary": "Backend dev"},
                    "created_at": datetime.now(UTC),
                }])
            if "from ( select job_id" in s and "kind = 'save'" in s:
                return FakeCursor(list(saved_db))
            if s.startswith("delete from interactions"):
                jid = params[1]
                saved_db[:] = [r for r in saved_db if r["id"] != jid]
                return FakeCursor()
            if s.startswith("insert into interactions"):
                return FakeCursor()
            return FakeCursor([{"?column?": 1}])

        def cursor(self):
            return FakeCursor()

        async def commit(self):
            return None

    class FakePool:
        @asynccontextmanager
        async def connection(self):
            yield FakeConn()

    async def fake_open_pool(*a, **kw):
        return FakePool()

    async def fake_close_pool():
        return None

    async def fake_retrieve(query, qvec, f, mode="hybrid", k=None):
        retrieve_calls["n"] += 1
        return RetrievalResult(hits=[Hit(id=42, score=0.95, lexical_rank=1, dense_rank=1)],
                               timings_ms={"lexical": 4.0, "dense": 5.0, "fuse": 0.2})

    async def fake_rerank(query, hits, k=None, use_ltr=True, need_emb=True):
        return [{"id": 42, "stage2_score": 0.99}], {"rerank": 12.0, "ltr": 1.0}

    async def fake_hydrate(ids):
        return {
            42: {
                "id": 42,
                "title": "Backend Engineer",
                "company": "Razorpay",
                "location": "Bengaluru",
                "country": "IN",
                "work_mode": "hybrid",
                "seniority": "mid",
                "skills": ["python", "fastapi"],
                "url": "https://example.com/jobs/42",
                "posted_at": datetime.now(UTC),
                "snippet": "Build APIs in Python",
            }
        }

    monkeypatch.setattr(main, "open_pool", fake_open_pool)
    monkeypatch.setattr(main, "close_pool", fake_close_pool)
    monkeypatch.setattr(main.aioredis, "from_url", lambda *a, **kw: fake_redis)
    monkeypatch.setattr(main, "embed_query", lambda text: np.ones(384, dtype=np.float32))
    monkeypatch.setattr(main, "retrieve", fake_retrieve)
    monkeypatch.setattr(main, "rerank", fake_rerank)
    monkeypatch.setattr(main, "hydrate", fake_hydrate)
    monkeypatch.setattr(security, "pool", lambda: FakePool())
    monkeypatch.setattr(api_v1, "pool", lambda: FakePool())
    monkeypatch.setattr(recommend, "pool", lambda: FakePool())

    import app.rerank as rerank_mod
    monkeypatch.setattr(rerank_mod, "rerank_scores", lambda q, docs: np.ones(len(docs), dtype=np.float32))

    with TestClient(main.app) as client:
        # 1. Search cache miss -> hit -> invalidate on index bump
        r1 = client.post("/v1/search", json={"query": "python backend"})
        assert r1.status_code == 200
        assert r1.json()["cached"] is False
        assert retrieve_calls["n"] == 1

        r2 = client.post("/v1/search", json={"query": "python backend"})
        assert r2.status_code == 200
        assert r2.json()["cached"] is True
        assert retrieve_calls["n"] == 1  # served from Redis cache

        # Simulate incremental index update bumping index version
        import asyncio
        asyncio.run(cache.bump_index_version(fake_redis))

        r3 = client.post("/v1/search", json={"query": "python backend"})
        assert r3.status_code == 200
        assert r3.json()["cached"] is False
        assert retrieve_calls["n"] == 2

        # 2. Saved jobs endpoint + unsave
        headers = {"Authorization": f"Bearer {token}"}
        rs = client.get(f"/v1/users/{user_id}/saved", headers=headers)
        assert rs.status_code == 200
        assert rs.json()["saved_ids"] == [42]

        rd = client.delete(f"/v1/users/{user_id}/saved/42", headers=headers)
        assert rd.status_code == 200
        rs2 = client.get(f"/v1/users/{user_id}/saved", headers=headers)
        assert rs2.json()["saved_ids"] == []

        # 3. Missing/invalid bearer token rejected
        assert client.get(f"/v1/users/{user_id}/saved").status_code == 401
        assert client.get(f"/v1/users/{user_id}/saved", headers={"Authorization": "Bearer wrong"}).status_code == 403
