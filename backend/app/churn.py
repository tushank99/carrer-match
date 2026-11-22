"""Churn simulator: replay add / update / expire events against the live index while serving queries.

Phase 1 (baseline): queries only. Phase 2 (churn): queries + write events + the incremental embedder.
Reports query latency P50/P95 in both phases, write throughput, embed freshness lag and stale-result rate.
All simulated rows use source='sim' and are deleted at the end.
"""
import asyncio
import json
import random
import time
import uuid
from pathlib import Path

from anyio import to_thread

from app.db import pool
from app.embeddings import embed_query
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


async def _search(q: str) -> tuple[float, list[int]]:
    t0 = time.perf_counter()
    qvec = await to_thread.run_sync(embed_query, q)
    res = await retrieve(q, qvec, Filters(include_archive=True), "hybrid", k=100)
    cands, _ = await rerank(q, res.hits, k=20)
    return (time.perf_counter() - t0) * 1000, [c["id"] for c in cands[:10]]


async def simulate(duration_s: int = 120, events_per_hour: int = 3600, qps: float = 1.0) -> dict:
    queries = [json.loads(line)["query"] for line in (EVAL_DIR / "synthetic.jsonl").read_text("utf-8").splitlines()
               if line.strip()] or ["python backend engineer"]
    async with pool().connection() as conn:
        templates = [r["id"] for r in await (await conn.execute(
            "SELECT id FROM jobs WHERE expired_at IS NULL AND dup_of IS NULL AND source <> 'sim' "
            "ORDER BY random() LIMIT 2000")).fetchall()]

    stop = asyncio.Event()
    stats = {"baseline_ms": [], "churn_ms": [], "events": {"add": 0, "update": 0, "expire": 0},
             "stale_results": 0, "results_checked": 0}
    sim_live: list[int] = []

    async def query_loop(bucket: str, until: float):
        while time.perf_counter() < until:
            ms, ids = await _search(random.choice(queries))
            stats[bucket].append(ms)
            if ids:
                async with pool().connection() as conn:
                    r = await (await conn.execute(
                        "SELECT count(*) AS n FROM jobs WHERE id = ANY(%s) AND expired_at IS NOT NULL",
                        (ids,))).fetchone()
                stats["stale_results"] += r["n"]
                stats["results_checked"] += len(ids)
            await asyncio.sleep(max(0.0, 1 / qps - ms / 1000))

    async def write_loop():
        interval = 3600 / events_per_hour
        while not stop.is_set():
            kind = random.choices(["add", "update", "expire"], weights=[5, 3, 2])[0]
            if kind != "add" and not sim_live:
                kind = "add"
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
                    jid = sim_live.pop(random.randrange(len(sim_live)))
                    await conn.execute("UPDATE jobs SET expired_at = now() WHERE id = %s", (jid,))
                await conn.commit()
            stats["events"][kind] += 1
            await asyncio.sleep(interval)

    async def embed_loop():
        while not stop.is_set():
            n = await embed_pending(batch=64, max_batches=1)
            if not n:
                await asyncio.sleep(0.5)

    try:
        half = duration_s / 2
        await query_loop("baseline_ms", time.perf_counter() + half)
        t_churn = time.perf_counter()
        bg = [asyncio.create_task(write_loop()), asyncio.create_task(embed_loop())]
        await query_loop("churn_ms", time.perf_counter() + half)
        stop.set()
        await asyncio.gather(*bg, return_exceptions=True)
        churn_s = time.perf_counter() - t_churn
        await embed_pending(batch=64)  # drain so lag is measured for every sim row
        async with pool().connection() as conn:
            lag = await (await conn.execute(
                "SELECT extract(epoch FROM embedded_at - updated_at) AS s FROM jobs "
                "WHERE source = 'sim' AND embedded_at IS NOT NULL")).fetchall()
    finally:
        async with pool().connection() as conn:
            await conn.execute("DELETE FROM jobs WHERE source = 'sim'")
            await conn.commit()

    lags = [float(r["s"]) for r in lag]
    total_events = sum(stats["events"].values())
    report = {
        "duration_s": duration_s, "target_events_per_hour": events_per_hour,
        "events": stats["events"], "achieved_events_per_hour": round(total_events / churn_s * 3600),
        "query_p50_ms": {"baseline": _pct(stats["baseline_ms"], 50), "churn": _pct(stats["churn_ms"], 50)},
        "query_p95_ms": {"baseline": _pct(stats["baseline_ms"], 95), "churn": _pct(stats["churn_ms"], 95)},
        "queries": {"baseline": len(stats["baseline_ms"]), "churn": len(stats["churn_ms"])},
        "embed_freshness_lag_s": {"p50": _pct(lags, 50), "p95": _pct(lags, 95)},
        "stale_result_rate": round(stats["stale_results"] / max(1, stats["results_checked"]), 4),
    }
    Path(EVAL_DIR).mkdir(parents=True, exist_ok=True)
    (EVAL_DIR / "churn.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
