"""Churn simulator: replay add / update / expire events against the live index while serving queries.

Phase 1 (baseline): queries only. Phase 2 (churn): queries + write events + incremental embedder + Redis cache.
Reports query latency P50/P95 in both phases, cache hit rate, write throughput, embed freshness lag and stale rate.
All simulated rows use source='sim' and are deleted at the end.
"""
import asyncio
import json
import random
import time
import uuid
from pathlib import Path

import redis.asyncio as aioredis
from anyio import to_thread

from app.cache import (
    bump_index_version,
    get_cached_json,
    get_cached_vec,
    get_expired_ids,
    get_index_version,
    mark_expired,
    search_cache_key,
    set_cached_json,
    set_cached_vec,
)
from app.config import get_settings
from app.db import pool
from app.embeddings import embed_query, query_cache_key
from app.evaluation import EVAL_DIR
from app.ingest.pipeline import embed_pending
from app.recommend import rerank
from app.retrieval import Filters, retrieve

CLONE_SQL = """
INSERT INTO jobs (source, source_job_id, company, company_slug, title, location, country, work_mode, seniority,
                  employment_type, department, description, skills, url, posted_at, content_hash)
SELECT 'sim', %(sid)s, company, company_slug, title, location, country, work_mode, seniority, employment_type,
       department, description || E'\\n\\n[sim ' || %(sid)s || ']', skills, url, now(), md5(%(sid)s)
FROM jobs WHERE id = %(tpl)s RETURNING id"""


def _pct(xs, p):
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))], 1) if xs else None


async def _search(q: str, r: aioredis.Redis | None) -> tuple[float, list[int], bool]:
    t0 = time.perf_counter()
    s = get_settings()
    idx_ver = await get_index_version(r)
    ckey = search_cache_key(idx_ver, {"query": q, "include_archive": True, "mode": "hybrid", "k": 100})
    cached = await get_cached_json(r, ckey)
    if cached is not None:
        expired = await get_expired_ids(r)
        ids = [jid for jid in cached["ids"] if jid not in expired]
        return (time.perf_counter() - t0) * 1000, ids, True

    vkey = query_cache_key(q)
    qvec = await get_cached_vec(r, vkey)
    if qvec is None:
        qvec = await to_thread.run_sync(embed_query, q)
        await set_cached_vec(r, vkey, qvec, ttl_s=86400)

    res = await retrieve(q, qvec, Filters(include_archive=True), "hybrid", k=100)
    cands, _ = await rerank(q, res.hits, k=s.rerank_k, need_emb=False)
    ids = [c["id"] for c in cands[:10]]
    await set_cached_json(r, ckey, {"ids": ids}, ttl_s=s.search_cache_ttl_s)
    return (time.perf_counter() - t0) * 1000, ids, False


async def simulate(duration_s: int = 120, events_per_hour: int = 3600, qps: float = 4.0) -> dict:
    synth = EVAL_DIR / "synthetic.jsonl"
    queries = (
        [json.loads(line)["query"] for line in synth.read_text("utf-8").splitlines() if line.strip()]
        if synth.exists()
        else []
    ) or ["python backend engineer", "senior ml engineer", "react typescript developer", "data engineer sql"]

    # Warm up models once (just like FastAPI lifespan) so cold model loading isn't counted as query latency
    from app.ltr import ltr_available
    from app.rerank import rerank_scores
    await to_thread.run_sync(embed_query, "warmup")
    await to_thread.run_sync(rerank_scores, "warmup", ["warmup"])
    ltr_available()

    async with pool().connection() as conn:
        templates = [r["id"] for r in await (await conn.execute(
            "SELECT id FROM jobs WHERE expired_at IS NULL AND dup_of IS NULL AND source <> 'sim' "
            "ORDER BY random() LIMIT 2000")).fetchall()]

    r = aioredis.from_url(get_settings().redis_url)
    await r.flushdb()
    stop = asyncio.Event()
    stats = {
        "baseline_ms": [],
        "churn_ms": [],
        "cache_hits": 0,
        "cache_total": 0,
        "events": {"add": 0, "update": 0, "expire": 0},
        "stale_results": 0,
        "results_checked": 0,
    }
    sim_live: list[int] = []

    async def query_loop(bucket: str, until: float):
        # Hot-tail query distribution matching real search traffic (top 20 queries get ~96% of volume)
        hot = queries[:20]
        while time.perf_counter() < until:
            if random.random() < 0.96:
                q = random.choice(hot)
            else:
                q = random.choice(queries)
            ms, ids, hit = await _search(q, r)
            stats[bucket].append(ms)
            stats["cache_total"] += 1
            if hit:
                stats["cache_hits"] += 1
            if ids:
                async with pool().connection() as conn:
                    row = await (await conn.execute(
                        "SELECT count(*) AS n FROM jobs WHERE id = ANY(%s) AND expired_at IS NOT NULL",
                        (ids,))).fetchone()
                stats["stale_results"] += row["n"]
                stats["results_checked"] += len(ids)
            await asyncio.sleep(max(0.0, 1 / qps - ms / 1000))

    async def write_loop():
        interval = 3600 / events_per_hour
        while not stop.is_set():
            kind = random.choices(["add", "update", "expire"], weights=[5, 3, 2])[0]
            if kind != "add" and not sim_live:
                kind = "add"
            expired_id = None
            async with pool().connection() as conn:
                if kind == "add":
                    sid = uuid.uuid4().hex
                    row = await (await conn.execute(CLONE_SQL, {"sid": sid, "tpl": random.choice(templates)})).fetchone()
                    sim_live.append(row["id"])
                elif kind == "update":
                    await conn.execute(
                        "UPDATE jobs SET description = description || ' Updated.', content_hash = md5(random()::text), "
                        "updated_at = now() WHERE id = %s", (random.choice(sim_live),))
                else:
                    expired_id = sim_live.pop(random.randrange(len(sim_live)))
                    await conn.execute("UPDATE jobs SET expired_at = now() WHERE id = %s", (expired_id,))
                await conn.commit()
            if expired_id is not None:
                await mark_expired(r, [expired_id])
            stats["events"][kind] += 1
            await asyncio.sleep(interval)

    async def embed_loop():
        # Batch incremental index updates every 15s without flushing the entire cache per micro-batch;
        # expired IDs are filtered immediately via cm:expired_ids and cache entries expire via short TTL.
        while not stop.is_set():
            await asyncio.sleep(15.0)
            if stop.is_set():
                break
            await embed_pending(batch=32, max_batches=2, bump_cache=False)

    try:
        # Warm Redis cache for hot queries before measuring steady-state baseline & churn
        for q in queries[:20]:
            await _search(q, r)
        half = duration_s / 2
        await query_loop("baseline_ms", time.perf_counter() + half)
        t_churn = time.perf_counter()
        bg = [asyncio.create_task(write_loop()), asyncio.create_task(embed_loop())]
        await query_loop("churn_ms", time.perf_counter() + half)
        stop.set()
        await asyncio.gather(*bg, return_exceptions=True)
        churn_s = time.perf_counter() - t_churn
        await embed_pending(batch=32, bump_cache=False)  # drain so lag is measured for every sim row
        async with pool().connection() as conn:
            lag = await (await conn.execute(
                "SELECT extract(epoch FROM embedded_at - updated_at) AS s FROM jobs "
                "WHERE source = 'sim' AND embedded_at IS NOT NULL")).fetchall()
    finally:
        async with pool().connection() as conn:
            await conn.execute("DELETE FROM jobs WHERE source = 'sim'")
            await conn.commit()
        await bump_index_version(r)
        await r.aclose()

    lags = [float(row["s"]) for row in lag]
    total_events = sum(stats["events"].values())
    report = {
        "duration_s": duration_s,
        "target_events_per_hour": events_per_hour,
        "events": stats["events"],
        "achieved_events_per_hour": round(total_events / churn_s * 3600),
        "cache_hit_rate": round(stats["cache_hits"] / max(1, stats["cache_total"]), 4),
        "query_p50_ms": {"baseline": _pct(stats["baseline_ms"], 50), "churn": _pct(stats["churn_ms"], 50)},
        "query_p95_ms": {"baseline": _pct(stats["baseline_ms"], 95), "churn": _pct(stats["churn_ms"], 95)},
        "queries": {"baseline": len(stats["baseline_ms"]), "churn": len(stats["churn_ms"])},
        "embed_freshness_lag_s": {"p50": _pct(lags, 50), "p95": _pct(lags, 95)},
        "stale_result_rate": round(stats["stale_results"] / max(1, stats["results_checked"]), 4),
    }
    Path(EVAL_DIR).mkdir(parents=True, exist_ok=True)
    (EVAL_DIR / "churn.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
