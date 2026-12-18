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
from app.cache import (
    get_cached_json,
    get_cached_vec,
    get_expired_ids,
    get_index_version,
    search_cache_key,
    set_cached_json,
    set_cached_vec,
)
from app.config import get_settings
from app.db import close_pool, open_pool, pool
from app.embeddings import active_provider, embed_query, query_cache_key
from app.recommend import rerank
from app.retrieval import Filters, Mode, hydrate, retrieve
from app.security import rate_limit

settings = get_settings()
logging.basicConfig(level=settings.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    await open_pool()
    app.state.redis = aioredis.from_url(settings.redis_url) if settings.redis_url else None
    if active_provider() == "local":
        await to_thread.run_sync(embed_query, "warmup")
        from app.rerank import rerank_scores
        await to_thread.run_sync(rerank_scores, "warmup", ["warmup"])
    from app.ltr import ltr_available
    ltr_available()
    yield
    if app.state.redis is not None:
        await app.state.redis.aclose()
    await close_pool()


app = FastAPI(title="CareerMatch API", version="0.1.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware,
                   allow_origins=[o.strip() for o in settings.allowed_origins.split(",") if o.strip()],
                   allow_methods=["GET", "POST", "DELETE"], allow_headers=["authorization", "content-type"])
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
    cached: bool = False


async def cached_query_vec(text: str) -> tuple[np.ndarray, bool]:
    key = query_cache_key(text)
    r = app.state.redis
    cached = await get_cached_vec(r, key)
    if cached is not None:
        return cached, True
    vec = await to_thread.run_sync(embed_query, text)
    await set_cached_vec(r, key, vec, ttl_s=86400)
    return vec, False


@app.post("/v1/search", response_model=SearchResponse, dependencies=[rate_limit("search", 60, 60)])
async def search(req: SearchRequest):
    t_all = time.perf_counter()
    r = getattr(app.state, "redis", None)
    idx_ver = await get_index_version(r)
    ckey = search_cache_key(idx_ver, req.model_dump(mode="json"))
    cached_resp = await get_cached_json(r, ckey)
    if cached_resp is not None:
        expired = await get_expired_ids(r)
        if expired:
            cached_resp["results"] = [job for job in cached_resp["results"] if job["id"] not in expired]
        ms = round((time.perf_counter() - t_all) * 1000, 2)
        cached_resp["timings_ms"] = {"cache_hit": ms, "total": ms}
        cached_resp["cached"] = True
        return SearchResponse(**cached_resp)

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
        cands, t = await rerank(req.query, hits, need_emb=False)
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
        row = rows.get(h.id)
        if not row:
            continue
        out.append(JobOut(
            id=h.id, title=row["title"], company=row["company"], location=row["location"], country=row["country"],
            work_mode=row["work_mode"], seniority=row["seniority"], skills=row["skills"], url=row["url"],
            posted_at=row["posted_at"], snippet=row["snippet"], score=round(h.score, 6),
            debug={"lexical_rank": h.lexical_rank, "dense_rank": h.dense_rank,
                   "lexical_score": h.lexical_score, "dense_score": h.dense_score} if req.debug else None,
        ))
    timings["total"] = round((time.perf_counter() - t_all) * 1000, 2)
    resp = SearchResponse(results=out, candidates=len(res.hits), timings_ms=timings, cached=False)
    await set_cached_json(r, ckey, resp.model_dump(mode="json"), ttl_s=settings.search_cache_ttl_s)
    return resp


@app.get("/v1/jobs/{job_id}", dependencies=[rate_limit("read", 120, 60)])
async def get_job(job_id: int):
    async with pool().connection() as conn:
        row = await (await conn.execute(
            "SELECT id, source, company, title, location, country, work_mode, seniority, employment_type, "
            "department, description, skills, url, salary_min, salary_max, salary_currency, posted_at, "
            "first_seen_at, expired_at FROM jobs WHERE id = %s", (job_id,))).fetchone()
    if not row:
        raise HTTPException(404, "job not found")
    return row


@app.get("/v1/stats", dependencies=[rate_limit("read", 120, 60)])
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
        if app.state.redis is not None:
            await app.state.redis.ping()
    except Exception as e:
        raise HTTPException(503, f"not ready: {e!r}") from e
    return {"ok": True}
