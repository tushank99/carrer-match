"""Redis caching layer with index-version invalidation on incremental index updates."""
import hashlib
import logging
from contextlib import asynccontextmanager

import numpy as np
import orjson
import redis.asyncio as aioredis

from app.config import get_settings

log = logging.getLogger(__name__)

IDX_VER_KEY = "cm:idx_version"
USER_VER_PREFIX = "cm:user_version:"
EXPIRED_IDS_KEY = "cm:expired_ids"


@asynccontextmanager
async def _client(r: aioredis.Redis | None = None):
    if r is not None:
        yield r
        return
    tmp = aioredis.from_url(get_settings().redis_url)
    try:
        yield tmp
    finally:
        await tmp.aclose()


def _hash_payload(payload: dict) -> str:
    raw = orjson.dumps(payload, option=orjson.OPT_SORT_KEYS)
    return hashlib.sha1(raw).hexdigest()


async def get_index_version(r: aioredis.Redis | None) -> str:
    if r is None:
        return "0"
    try:
        val = await r.get(IDX_VER_KEY)
        if val is None:
            return "0"
        return val.decode() if isinstance(val, (bytes, bytearray)) else str(val)
    except aioredis.RedisError:
        log.warning("redis unavailable; using default index version")
        return "0"


async def bump_index_version(r: aioredis.Redis | None = None) -> int | None:
    """Increment the global index version so stale search/recommendation cache entries are bypassed."""
    try:
        async with _client(r) as client:
            return int(await client.incr(IDX_VER_KEY))
    except aioredis.RedisError:
        log.warning("redis unavailable; skipping index version bump")
        return None


async def get_user_version(r: aioredis.Redis | None, user_id: str) -> str:
    if r is None:
        return "0"
    try:
        val = await r.get(f"{USER_VER_PREFIX}{user_id}")
        if val is None:
            return "0"
        return val.decode() if isinstance(val, (bytes, bytearray)) else str(val)
    except aioredis.RedisError:
        return "0"


async def bump_user_version(r: aioredis.Redis | None, user_id: str) -> int | None:
    if r is None:
        return None
    try:
        return int(await r.incr(f"{USER_VER_PREFIX}{user_id}"))
    except aioredis.RedisError:
        log.warning("redis unavailable; skipping user version bump")
        return None


def search_cache_key(idx_version: str, payload: dict) -> str:
    return f"cm:search:{idx_version}:{_hash_payload(payload)}"


def recs_cache_key(user_id: str, idx_version: str, user_version: str, limit: int, filters_dict: dict) -> str:
    return f"cm:recs:{user_id}:{idx_version}:{user_version}:{_hash_payload({'limit': limit, 'filters': filters_dict})}"


async def get_cached_json(r: aioredis.Redis | None, key: str) -> dict | None:
    if r is None:
        return None
    try:
        raw = await r.get(key)
        if raw:
            return orjson.loads(raw)
    except aioredis.RedisError:
        log.warning("redis unavailable; cache read skipped")
    return None


async def set_cached_json(r: aioredis.Redis | None, key: str, value: dict, ttl_s: int = 300) -> None:
    if r is None:
        return
    try:
        await r.set(key, orjson.dumps(value), ex=ttl_s)
    except aioredis.RedisError:
        log.warning("redis unavailable; cache write skipped")


async def get_cached_vec(r: aioredis.Redis | None, key: str) -> np.ndarray | None:
    if r is None:
        return None
    try:
        raw = await r.get(key)
        if raw:
            return np.frombuffer(raw, dtype=np.float32)
    except aioredis.RedisError:
        log.warning("redis unavailable; embedding cache read skipped")
    return None


async def set_cached_vec(r: aioredis.Redis | None, key: str, vec: np.ndarray, ttl_s: int = 86400) -> None:
    if r is None:
        return
    try:
        await r.set(key, vec.astype(np.float32).tobytes(), ex=ttl_s)
    except aioredis.RedisError:
        pass


async def mark_expired(r: aioredis.Redis | None, job_ids: list[int], ttl_s: int = 600) -> None:
    """Record incrementally expired job ids so cached search results filter them out without flushing cache."""
    if not job_ids:
        return
    try:
        async with _client(r) as client:
            await client.sadd(EXPIRED_IDS_KEY, *(str(j) for j in job_ids))
            await client.expire(EXPIRED_IDS_KEY, ttl_s)
    except aioredis.RedisError:
        log.warning("redis unavailable; skipping expired id tracking")


async def get_expired_ids(r: aioredis.Redis | None) -> set[int]:
    if r is None:
        return set()
    try:
        members = await r.smembers(EXPIRED_IDS_KEY)
        return {int(m) for m in members}
    except aioredis.RedisError:
        return set()
