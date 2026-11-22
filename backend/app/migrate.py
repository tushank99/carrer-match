"""Minimal forward-only SQL migrations: migrations/NNN_name.sql applied in order, tracked in schema_migrations."""
import logging
from pathlib import Path

from app.db import pool

log = logging.getLogger(__name__)
MIGRATIONS_DIR = Path(__file__).resolve().parent.parent / "migrations"


async def run_migrations() -> list[str]:
    applied_now: list[str] = []
    async with pool().connection() as conn:
        await conn.execute(
            "CREATE TABLE IF NOT EXISTS schema_migrations (name TEXT PRIMARY KEY, applied_at TIMESTAMPTZ DEFAULT now())"
        )
        # serialize concurrent migrators (api + worker starting together)
        await conn.execute("SELECT pg_advisory_lock(727001)")
        try:
            done = {r["name"] for r in await (await conn.execute("SELECT name FROM schema_migrations")).fetchall()}
            await conn.commit()
            for f in sorted(MIGRATIONS_DIR.glob("*.sql")):
                if f.name in done:
                    continue
                async with conn.transaction():
                    await conn.execute(f.read_text(encoding="utf-8"))
                    await conn.execute("INSERT INTO schema_migrations (name) VALUES (%s)", (f.name,))
                log.info("applied migration %s", f.name)
                applied_now.append(f.name)
        finally:
            await conn.execute("SELECT pg_advisory_unlock(727001)")
            await conn.commit()
    return applied_now
