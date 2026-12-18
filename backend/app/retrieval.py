"""Stage 1 — retrieval. BM25 (ParadeDB pg_search) ∥ dense (pgvector HNSW) under the same filters, fused by RRF."""
import asyncio
import re
import time
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from app.config import get_settings
from app.db import pool, vec_literal

Mode = Literal["lexical", "dense", "hybrid"]
LIVE = "j.expired_at IS NULL AND j.dup_of IS NULL"
_FTS_TOK = re.compile(r"[a-z0-9]+")
_backend_cache: Literal["paradedb", "fts"] | None = None
_iter_scan_cache: bool | None = None


class Filters(BaseModel):
    location: str | None = Field(None, description="substring match, e.g. 'bengaluru'")
    country: str | None = Field(None, description="ISO-2, e.g. 'IN'")
    work_mode: list[Literal["remote", "hybrid", "onsite", "unknown"]] | None = None
    seniority: list[Literal["intern", "entry", "mid", "senior", "lead", "unknown"]] | None = None
    posted_within_days: int | None = Field(None, ge=1, le=365)
    companies: list[str] | None = Field(None, description="company slugs")
    skills_any: list[str] | None = None
    include_archive: bool = Field(False, description="include static Kaggle rows")
    exclude_ids: list[int] | None = None


def build_where(f: Filters) -> tuple[str, dict]:
    clauses, p = [LIVE], {}
    if f.location:
        clauses.append("(j.location ILIKE %(loc)s OR j.work_mode = 'remote')")
        p["loc"] = f"%{f.location}%"
    if f.country:
        clauses.append("(j.country = %(country)s OR j.country IS NULL AND j.work_mode = 'remote')")
        p["country"] = f.country.upper()
    if f.work_mode:
        clauses.append("j.work_mode = ANY(%(wm)s)")
        p["wm"] = f.work_mode
    if f.seniority:
        clauses.append("j.seniority = ANY(%(sen)s)")
        p["sen"] = f.seniority
    if f.posted_within_days:
        clauses.append("coalesce(j.posted_at, j.first_seen_at) >= now() - make_interval(days => %(days)s)")
        p["days"] = f.posted_within_days
    if f.companies:
        clauses.append("j.company_slug = ANY(%(cos)s)")
        p["cos"] = f.companies
    if f.skills_any:
        clauses.append("j.skills && %(skills)s::text[]")
        p["skills"] = [s.lower() for s in f.skills_any]
    if not f.include_archive:
        clauses.append("j.source <> 'kaggle'")
    if f.exclude_ids:
        clauses.append("NOT (j.id = ANY(%(excl)s))")
        p["excl"] = f.exclude_ids
    return " AND ".join(clauses), p


@dataclass
class Hit:
    id: int
    score: float
    lexical_rank: int | None = None
    dense_rank: int | None = None
    lexical_score: float | None = None
    dense_score: float | None = None


@dataclass
class RetrievalResult:
    hits: list[Hit]
    timings_ms: dict[str, float] = field(default_factory=dict)


def build_fts_query(query: str) -> str:
    tokens = _FTS_TOK.findall((query or "").lower())
    # Deduplicate while preserving order; limit terms so long resume queries stay fast
    seen = list(dict.fromkeys(tokens))[:16]
    return " | ".join(seen)


async def _lexical_backend() -> Literal["paradedb", "fts"]:
    global _backend_cache
    mode = get_settings().search_backend
    if mode in ("paradedb", "fts"):
        return mode
    if _backend_cache is None:
        async with pool().connection() as conn:
            row = await (await conn.execute(
                "SELECT 1 FROM pg_extension WHERE extname = 'pg_search'"
            )).fetchone()
        _backend_cache = "paradedb" if row else "fts"
    return _backend_cache


async def lexical_search(query: str, f: Filters, k: int) -> list[tuple[int, float]]:
    """BM25 via ParadeDB when available, or weighted PostgreSQL FTS (`tsvector` + GIN) on Neon."""
    where, p = build_where(f)
    backend = await _lexical_backend()
    if backend == "paradedb":
        sql = f"""
            SELECT j.id, pdb.score(j.id) AS score
            FROM jobs j
            WHERE (j.title ||| %(q)s::text::pdb.boost(2) OR j.description ||| %(q)s::text) AND {where}
            ORDER BY pdb.score(j.id) DESC, j.id
            LIMIT %(k)s"""
        params = {**p, "q": query[:1000], "k": k}
    else:
        tsq = build_fts_query(query)
        if not tsq:
            return []
        sql = f"""
            WITH q AS (SELECT to_tsquery('english', %(tsq)s) AS tsq)
            SELECT j.id, ts_rank_cd('{{0.1, 0.2, 0.4, 1.0}}', j.fts_doc, q.tsq, 32) AS score
            FROM jobs j, q
            WHERE j.fts_doc @@ q.tsq AND {where}
            ORDER BY score DESC, j.id
            LIMIT %(k)s"""
        params = {**p, "tsq": tsq, "k": k}
    async with pool().connection() as conn:
        rows = await (await conn.execute(sql, params)).fetchall()
    return [(r["id"], float(r["score"])) for r in rows]


async def dense_search(qvec: np.ndarray, f: Filters, k: int) -> list[tuple[int, float]]:
    """HNSW vector search (with pgvector 0.8 iterative scans when available)."""
    global _iter_scan_cache
    s = get_settings()
    where, p = build_where(f)
    sql = f"""
        SELECT j.id, 1 - (j.embedding <=> %(v)s::halfvec) AS score
        FROM jobs j
        WHERE j.embedding IS NOT NULL AND {where}
        ORDER BY j.embedding <=> %(v)s::halfvec LIMIT %(k)s"""
    async with pool().connection() as conn:
        if _iter_scan_cache is None:
            row = await (await conn.execute(
                "SELECT 1 FROM pg_settings WHERE name = 'hnsw.iterative_scan'"
            )).fetchone()
            _iter_scan_cache = row is not None
        async with conn.transaction():
            await conn.execute("SELECT set_config('hnsw.ef_search', %s, true)", (str(max(s.hnsw_ef_search, k)),))
            if _iter_scan_cache:
                await conn.execute("SELECT set_config('hnsw.iterative_scan', 'relaxed_order', true)")
            rows = await (await conn.execute(sql, {**p, "v": vec_literal(qvec), "k": k})).fetchall()
    rows = sorted(rows, key=lambda r: -r["score"])
    return [(r["id"], float(r["score"])) for r in rows]


def rrf_fuse(lists: dict[str, list[tuple[int, float]]], k: int = 60) -> list[Hit]:
    hits: dict[int, Hit] = {}
    for name, ranked in lists.items():
        for rank, (doc_id, score) in enumerate(ranked, start=1):
            h = hits.setdefault(doc_id, Hit(id=doc_id, score=0.0))
            h.score += 1.0 / (k + rank)
            setattr(h, f"{name}_rank", rank)
            setattr(h, f"{name}_score", score)
    return sorted(hits.values(), key=lambda h: -h.score)


async def retrieve(query: str, qvec: np.ndarray | None, f: Filters, mode: Mode = "hybrid",
                   k: int | None = None) -> RetrievalResult:
    s = get_settings()
    k = k or s.retrieval_k
    timings: dict[str, float] = {}

    async def timed(name, coro):
        t0 = time.perf_counter()
        r = await coro
        timings[name] = round((time.perf_counter() - t0) * 1000, 2)
        return r

    tasks = {}
    if mode in ("lexical", "hybrid"):
        tasks["lexical"] = timed("lexical", lexical_search(query, f, k))
    if mode in ("dense", "hybrid"):
        assert qvec is not None
        tasks["dense"] = timed("dense", dense_search(qvec, f, k))
    results = dict(zip(tasks, await asyncio.gather(*tasks.values())))

    t0 = time.perf_counter()
    if mode == "hybrid":
        hits = rrf_fuse(results, s.rrf_k)[:k]
    else:
        name = mode
        hits = [Hit(id=i, score=sc, **{f"{name}_rank": r, f"{name}_score": sc})
                for r, (i, sc) in enumerate(results[name], 1)]
    timings["fuse"] = round((time.perf_counter() - t0) * 1000, 2)
    return RetrievalResult(hits=hits, timings_ms=timings)


async def hydrate(ids: list[int]) -> dict[int, dict]:
    if not ids:
        return {}
    async with pool().connection() as conn:
        rows = await (await conn.execute(
            """SELECT id, source, company, title, location, country, work_mode, seniority, employment_type,
                      skills, url, salary_min, salary_max, salary_currency,
                      coalesce(posted_at, first_seen_at) AS posted_at, left(description, 400) AS snippet
               FROM jobs WHERE id = ANY(%s)""", (ids,))).fetchall()
    return {r["id"]: r for r in rows}
