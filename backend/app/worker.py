"""arq worker: scheduled ingest + continuous incremental embedding."""
import logging

from arq import cron
from arq.connections import RedisSettings

from app.config import get_settings
from app.db import close_pool, open_pool
from app.ingest.pipeline import embed_pending, ingest_all
from app.migrate import run_migrations

settings = get_settings()
logging.basicConfig(level=settings.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


async def startup(ctx):
    await open_pool(min_size=1, max_size=8)
    await run_migrations()


async def shutdown(ctx):
    await close_pool()


async def task_ingest(ctx):
    res = await ingest_all()
    return [r.__dict__ for r in res]


async def task_embed(ctx):
    return await embed_pending(max_batches=20)


class WorkerSettings:
    functions = [task_ingest, task_embed]
    cron_jobs = [
        cron(task_ingest, hour={0, 6, 12, 18}, minute=0, unique=True, timeout=3600),
        cron(task_embed, minute=set(range(0, 60, 2)), unique=True, timeout=900),
    ]
    on_startup = startup
    on_shutdown = shutdown
    redis_settings = RedisSettings.from_dsn(settings.redis_url)
    max_jobs = 1  # embedding is CPU-bound; parallel jobs only fight over cores
