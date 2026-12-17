"""Ingest pipeline: fetch → normalize → upsert (hash-aware) → expire → dedupe; and incremental embedding."""
import asyncio
import logging
import time
from dataclasses import dataclass, field

import orjson
import yaml
from anyio import to_thread

from app.cache import bump_index_version
from app.config import get_settings
from app.db import pool, vec_literal
from app.embeddings import embed_passages, job_text
from app.ingest.normalize import JobRecord
from app.ingest.sources import BOARD_FETCHERS, BoardNotFound, make_client, utcnow

log = logging.getLogger(__name__)

_COLS = ["source", "source_job_id", "company", "company_slug", "title", "location", "country", "work_mode",
         "seniority", "employment_type", "department", "description", "skills", "url", "salary_min",
         "salary_max", "salary_currency", "posted_at", "content_hash"]
_UPDATABLE = [c for c in _COLS if c not in ("source", "source_job_id")]

UPSERT_SQL = f"""
INSERT INTO jobs ({", ".join(_COLS)}) VALUES ({", ".join("%(" + c + ")s" for c in _COLS)})
ON CONFLICT (source, source_job_id) DO UPDATE SET
    {", ".join(f"{c} = EXCLUDED.{c}" for c in _UPDATABLE)},
    last_seen_at = now(),
    expired_at = NULL,
    updated_at = CASE WHEN jobs.content_hash IS DISTINCT FROM EXCLUDED.content_hash
                      THEN now() ELSE jobs.updated_at END
RETURNING (xmax = 0) AS inserted, (updated_at = now()) AS touched
"""


@dataclass
class RunStats:
    source: str
    boards_ok: int = 0
    boards_failed: int = 0
    jobs_seen: int = 0
    jobs_new: int = 0
    jobs_updated: int = 0
    jobs_expired: int = 0
    errors: list[dict] = field(default_factory=list)


async def upsert_jobs(conn, records: list[JobRecord], stats: RunStats) -> None:
    if not records:
        return
    rows = [r.model_dump(include=set(_COLS)) for r in records]
    async with conn.cursor() as cur:
        await cur.executemany(UPSERT_SQL, rows, returning=True)
        while True:
            row = await cur.fetchone()
            if row:
                if row["inserted"]:
                    stats.jobs_new += 1
                elif row["touched"]:
                    stats.jobs_updated += 1
            if not cur.nextset():
                break
    stats.jobs_seen += len(records)


async def expire_board(conn, source: str, slug: str, seen_before, fetched: int) -> int:
    """Snapshot diff: anything on this board not seen in this fetch is closed. Guarded against API glitches."""
    s = get_settings()
    live = (await (await conn.execute(
        "SELECT count(*) AS n FROM jobs WHERE source=%s AND company_slug=%s AND expired_at IS NULL",
        (source, slug))).fetchone())["n"]
    if live > 20 and fetched < live * s.mass_expiry_guard_ratio:
        log.warning("mass-expiry guard: %s/%s fetched=%d live=%d — skipping expiry", source, slug, fetched, live)
        return 0
    cur = await conn.execute(
        "UPDATE jobs SET expired_at = now() WHERE source=%s AND company_slug=%s "
        "AND expired_at IS NULL AND last_seen_at < %s", (source, slug, seen_before))
    return cur.rowcount


async def dedupe() -> int:
    """Exact-content duplicates (reposts / cross-listed): keep the oldest id as canonical."""
    async with pool().connection() as conn:
        # release dups whose canonical has expired, so they can become canonical
        await conn.execute("""
            UPDATE jobs d SET dup_of = NULL FROM jobs c
            WHERE d.dup_of = c.id AND (c.expired_at IS NOT NULL OR c.content_hash <> d.content_hash)""")
        cur = await conn.execute("""
            WITH canon AS (
                SELECT content_hash, min(id) AS id FROM jobs WHERE expired_at IS NULL
                GROUP BY content_hash HAVING count(*) > 1)
            UPDATE jobs j SET dup_of = canon.id FROM canon
            WHERE j.content_hash = canon.content_hash AND j.expired_at IS NULL
              AND j.id <> canon.id AND j.dup_of IS DISTINCT FROM canon.id""")
        await conn.commit()
        changed = cur.rowcount
    if changed:
        await bump_index_version()
    return changed


def load_companies() -> dict[str, dict[str, str]]:
    with open(get_settings().companies_file, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


async def _record_run(stats: RunStats, started) -> None:
    async with pool().connection() as conn:
        await conn.execute(
            """INSERT INTO ingest_runs (source, started_at, finished_at, boards_ok, boards_failed, jobs_seen,
                                        jobs_new, jobs_updated, jobs_expired, errors)
               VALUES (%s, %s, now(), %s, %s, %s, %s, %s, %s, %s)""",
            (stats.source, started, stats.boards_ok, stats.boards_failed, stats.jobs_seen, stats.jobs_new,
             stats.jobs_updated, stats.jobs_expired, orjson.dumps(stats.errors[:50]).decode()))
        await conn.commit()


async def ingest_boards(source: str, only: list[str] | None = None) -> RunStats:
    fetch = BOARD_FETCHERS[source]
    boards = load_companies().get(source) or {}
    if only:
        boards = {k: v for k, v in boards.items() if k in only}
    stats, started = RunStats(source), utcnow()
    sem = asyncio.Semaphore(get_settings().http_concurrency)
    write_lock = asyncio.Lock()  # fetch in parallel, write one board at a time (BM25 index writes serialize anyway)

    async with make_client() as client:
        async def one(token: str, company: str):
            async with sem:
                t0 = utcnow()
                try:
                    records = await fetch(client, token, company)
                except BoardNotFound:
                    stats.boards_failed += 1
                    stats.errors.append({"board": token, "error": "404"})
                    return
                except Exception as e:  # noqa: BLE001 — one bad board must not kill the run
                    stats.boards_failed += 1
                    stats.errors.append({"board": token, "error": repr(e)[:300]})
                    log.exception("fetch failed %s/%s", source, token)
                    return
            try:
                async with write_lock, pool().connection() as conn:
                    async with conn.transaction():
                        await upsert_jobs(conn, records, stats)
                        stats.jobs_expired += await expire_board(conn, source, token, t0, len(records))
            except Exception as e:  # noqa: BLE001 — a bad batch rolls back this board only
                stats.boards_failed += 1
                stats.errors.append({"board": token, "error": "db: " + repr(e)[:300]})
                log.exception("upsert failed %s/%s", source, token)
                return
            stats.boards_ok += 1
            log.info("%s/%s: %d jobs", source, token, len(records))

        await asyncio.gather(*(one(t, c) for t, c in boards.items()))
    await _record_run(stats, started)
    if stats.jobs_new or stats.jobs_updated or stats.jobs_expired:
        await bump_index_version()
    return stats


async def ingest_all() -> list[RunStats]:
    results = [await ingest_boards(src) for src in BOARD_FETCHERS if load_companies().get(src)]
    n = await dedupe()
    log.info("dedupe marked %d duplicates", n)
    return results


async def embed_pending(batch: int = 256, max_batches: int | None = None, bump_cache: bool = True) -> int:
    """Embed only rows whose content changed since their last embedding. Safe to run concurrently with ingest:
    we store the hash we embedded, so a row edited mid-flight is simply picked up again next pass."""
    total, batches = 0, 0
    while max_batches is None or batches < max_batches:
        async with pool().connection() as conn:
            rows = await (await conn.execute(
                """SELECT id, title, company, location, skills, description, content_hash FROM jobs
                   WHERE expired_at IS NULL AND embedded_hash IS DISTINCT FROM content_hash
                   ORDER BY id LIMIT %s""", (batch,))).fetchall()
        if not rows:
            break
        t0 = time.perf_counter()
        texts = [job_text(r["title"], r["company"], r["location"], r["skills"], r["description"]) for r in rows]
        vecs = await to_thread.run_sync(embed_passages, texts)
        async with pool().connection() as conn:
            async with conn.cursor() as cur:
                await cur.executemany(
                    "UPDATE jobs SET embedding=%s::halfvec, embedded_hash=%s, embedded_at=now() WHERE id=%s",
                    [(vec_literal(v), r["content_hash"], r["id"]) for r, v in zip(rows, vecs)])
            await conn.commit()
        total += len(rows)
        batches += 1
        log.info("embedded %d rows (%.1f rows/s)", len(rows), len(rows) / (time.perf_counter() - t0))
        await asyncio.sleep(0)
    if total and bump_cache:
        await bump_index_version()
    return total
