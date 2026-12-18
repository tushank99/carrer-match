import asyncio
import os
import sys

from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from app.config import get_settings

if sys.platform == "win32":  # psycopg async needs a selector loop on Windows
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

_pool: AsyncConnectionPool | None = None


async def open_pool(min_size: int = 0, max_size: int = 10) -> AsyncConnectionPool:
    global _pool
    if _pool is None:
        url = get_settings().database_url
        if not url or (os.getenv("RENDER") and "@db:" in url):
            raise RuntimeError(
                "DATABASE_URL is not set in Render Environment Variables "
                "(currently defaulting to Docker host 'db'). Set DATABASE_URL to your Neon Postgres URL."
            )
        _pool = AsyncConnectionPool(
            url,
            min_size=min_size,
            max_size=max_size,
            max_idle=240,
            check=AsyncConnectionPool.check_connection,
            kwargs={"row_factory": dict_row},
            open=False,
        )
        await _pool.open(wait=True)
    return _pool


def pool() -> AsyncConnectionPool:
    if _pool is None:
        raise RuntimeError("DB pool not opened")
    return _pool


async def close_pool() -> None:
    global _pool
    if _pool is not None:
        await _pool.close()
        _pool = None


def vec_literal(v) -> str:
    """Serialize a vector for a `%s::halfvec` parameter."""
    return "[" + ",".join(f"{float(x):.6f}" for x in v) + "]"
