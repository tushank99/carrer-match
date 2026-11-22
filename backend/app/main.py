import logging
import time
from contextlib import asynccontextmanager
from datetime import datetime

import numpy as np
import redis.asyncio as aioredis
from anyio import to_thread
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.api_v1 import router as v1_router
from app.config import get_settings
from app.db import close_pool, open_pool, pool
from app.embeddings import embed_query, query_cache_key
from app.recommend import rerank
from app.retrieval import Filters, Mode, hydrate, retrieve

settings = get_settings()
logging.basicConfig(level=settings.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    await open_pool()
    app.state.redis = aioredis.from_url(settings.redis_url)
    await to_thread.run_sync(embed_query, "warmup")  # load models before first request
    from app.rerank import rerank_scores
    await to_thread.run_sync(rerank_scores, "warmup", ["warmup"])
    yield
    await app.state.redis.aclose()
    await close_pool()


app = FastAPI(title="CareerMatch API", version="0.1.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.include_router(v1_router)


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=4000)
    filters: Filters = Filters()
    mode: Mode = "hybrid"
    rerank: bool = True
    limit: int = Field(20, ge=1, le=100)
    debug: bool = False


class JobOut(BaseModel):
    id: int
    title: str
    company: str
    location: str | None
    country: str | None
    work_mode: str
    seniority: str
    skills: list[str]
    url: str | None
    posted_at: datetime | None
    snippet: str
    score: float
    debug: dict | None = None


class SearchResponse(BaseModel):
    results: list[JobOut]
    candidates: int
    timings_ms: dict[str, float]


async def cached_query_vec(text: str) -> tuple[np.ndarray, bool]:
    key = query_cache_key(text)
    r = app.state.redis
    try:
        raw = await r.get(key)
        if raw:
            return np.frombuffer(raw, dtype=np.float32), True
    except aioredis.RedisError:
        log.warning("redis unavailable; skipping cache")
    vec = await to_thread.run_sync(embed_query, text)
    try:
        await r.set(key, vec.astype(np.float32).tobytes(), ex=86400)
    except aioredis.RedisError:
        pass
    return vec, False


@app.post("/v1/search", response_model=SearchResponse)
async def search(req: SearchRequest):
    t_all = time.perf_counter()
    timings: dict[str, float] = {}
    qvec = None
    if req.mode != "lexical":
        t0 = time.perf_counter()
        qvec, hit = await cached_query_vec(req.query)
        timings["embed_cached" if hit else "embed"] = round((time.perf_counter() - t0) * 1000, 2)

    res = await retrieve(req.query, qvec, req.filters, req.mode)
    timings.update(res.timings_ms)

    hits = res.hits
    if req.rerank:
        cands, t = await rerank(req.query, hits)
        timings.update(t)
        by_id = {h.id: h for h in hits}
        for c in cands:
            by_id[c["id"]].score = c["stage2_score"]
        hits = [by_id[c["id"]] for c in cands]
    top = hits[: req.limit]
    t0 = time.perf_counter()
    rows = await hydrate([h.id for h in top])
    timings["hydrate"] = round((time.perf_counter() - t0) * 1000, 2)

    out = []
    for h in top:
        r = rows.get(h.id)
        if not r:
            continue
        out.append(JobOut(
            id=h.id, title=r["title"], company=r["company"], location=r["location"], country=r["country"],
            work_mode=r["work_mode"], seniority=r["seniority"], skills=r["skills"], url=r["url"],
            posted_at=r["posted_at"], snippet=r["snippet"], score=round(h.score, 6),
            debug={"lexical_rank": h.lexical_rank, "dense_rank": h.dense_rank,
                   "lexical_score": h.lexical_score, "dense_score": h.dense_score} if req.debug else None,
        ))
    timings["total"] = round((time.perf_counter() - t_all) * 1000, 2)
    return SearchResponse(results=out, candidates=len(res.hits), timings_ms=timings)


@app.get("/v1/jobs/{job_id}")
async def get_job(job_id: int):
    async with pool().connection() as conn:
        row = await (await conn.execute(
            "SELECT id, source, company, title, location, country, work_mode, seniority, employment_type, "
            "department, description, skills, url, salary_min, salary_max, salary_currency, posted_at, "
            "first_seen_at, expired_at FROM jobs WHERE id = %s", (job_id,))).fetchone()
    if not row:
        raise HTTPException(404, "job not found")
    return row


@app.get("/v1/stats")
async def stats():
    """Index health: size, embedding backlog, freshness lag."""
    async with pool().connection() as conn:
        by_source = await (await conn.execute("""
            SELECT source,
                   count(*) FILTER (WHERE expired_at IS NULL AND dup_of IS NULL) AS live,
                   count(*) FILTER (WHERE expired_at IS NOT NULL) AS expired,
                   count(*) FILTER (WHERE dup_of IS NOT NULL AND expired_at IS NULL) AS duplicates,
                   count(*) FILTER (WHERE expired_at IS NULL AND embedded_hash IS DISTINCT FROM content_hash)
                       AS pending_embed
            FROM jobs GROUP BY source ORDER BY source""")).fetchall()
        runs = await (await conn.execute("""
            SELECT DISTINCT ON (source) source, finished_at, boards_ok, boards_failed, jobs_seen, jobs_new,
                   jobs_updated, jobs_expired,
                   extract(epoch FROM now() - finished_at)::int AS freshness_lag_s
            FROM ingest_runs ORDER BY source, started_at DESC""")).fetchall()
        lag = await (await conn.execute("""
            SELECT extract(epoch FROM now() - min(updated_at))::int AS oldest_unembedded_s
            FROM jobs WHERE expired_at IS NULL AND embedded_hash IS DISTINCT FROM content_hash""")).fetchone()
    return {"sources": by_source, "last_runs": runs, **lag}


@app.get("/healthz")
async def healthz():
    return {"ok": True}


@app.get("/readyz")
async def readyz():
    try:
        async with pool().connection() as conn:
            await conn.execute("SELECT 1")
        await app.state.redis.ping()
    except Exception as e:  # noqa: BLE001
        raise HTTPException(503, f"not ready: {e!r}") from e
    return {"ok": True}
