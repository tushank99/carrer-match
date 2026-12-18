"""Caching layer using Redis when configured, with a bounded in-memory TTL fallback."""
import hashlib
import logging
import time
from collections import OrderedDict
from contextlib import asynccontextmanager

import numpy as np
import orjson
import redis.asyncio as aioredis

from app.config import get_settings

log = logging.getLogger(__name__)

IDX_VER_KEY = "cm:idx_version"
USER_VER_PREFIX = "cm:user_version:"
EXPIRED_IDS_KEY = "cm:expired_ids"

_MEM_MAX_JSON = 1000
_MEM_MAX_VEC = 500
_mem_json: OrderedDict[str, tuple[float, dict]] = OrderedDict()
_mem_vec: OrderedDict[str, tuple[float, np.ndarray]] = OrderedDict()
_mem_idx_ver = 0
_mem_user_ver: dict[str, int] = {}
_mem_expired: dict[int, float] = {}


def _mem_get_json(key: str) -> dict | None:
    item = _mem_json.get(key)
    if not item:
        return None
    exp, val = item
    if time.monotonic() > exp:
        _mem_json.pop(key, None)
        return None
    _mem_json.move_to_end(key)
    return val


def _mem_set_json(key: str, value: dict, ttl_s: int) -> None:
    _mem_json[key] = (time.monotonic() + ttl_s, value)
    _mem_json.move_to_end(key)
    while len(_mem_json) > _MEM_MAX_JSON:
        _mem_json.popitem(last=False)


def _mem_get_vec(key: str) -> np.ndarray | None:
    item = _mem_vec.get(key)
    if not item:
        return None
    exp, val = item
    if time.monotonic() > exp:
        _mem_vec.pop(key, None)
        return None
    _mem_vec.move_to_end(key)
    return val


def _mem_set_vec(key: str, vec: np.ndarray, ttl_s: int) -> None:
    _mem_vec[key] = (time.monotonic() + ttl_s, vec.astype(np.float32))
    _mem_vec.move_to_end(key)
    while len(_mem_vec) > _MEM_MAX_VEC:
        _mem_vec.popitem(last=False)


@asynccontextmanager
async def _client(r: aioredis.Redis | None = None):
    if r is not None:
        yield r
        return
    url = get_settings().redis_url
    if not url:
        yield None
        return
    tmp = aioredis.from_url(url)
    try:
        yield tmp
    finally:
        await tmp.aclose()


def _hash_payload(payload: dict) -> str:
    raw = orjson.dumps(payload, option=orjson.OPT_SORT_KEYS)
    return hashlib.sha1(raw).hexdigest()


async def get_index_version(r: aioredis.Redis | None) -> str:
    if r is None:
        return str(_mem_idx_ver)
    try:
        val = await r.get(IDX_VER_KEY)
        if val is None:
            return "0"
        return val.decode() if isinstance(val, (bytes, bytearray)) else str(val)
    except aioredis.RedisError:
        return str(_mem_idx_ver)


async def bump_index_version(r: aioredis.Redis | None = None) -> int | None:
    global _mem_idx_ver
    _mem_idx_ver += 1
    try:
        async with _client(r) as client:
            if client is None:
                return _mem_idx_ver
            return int(await client.incr(IDX_VER_KEY))
    except aioredis.RedisError:
        log.warning("redis unavailable; bumped in-memory index version")
        return _mem_idx_ver


async def get_user_version(r: aioredis.Redis | None, user_id: str) -> str:
    if r is None:
        return str(_mem_user_ver.get(user_id, 0))
    try:
        val = await r.get(f"{USER_VER_PREFIX}{user_id}")
        if val is None:
            return "0"
        return val.decode() if isinstance(val, (bytes, bytearray)) else str(val)
    except aioredis.RedisError:
        return str(_mem_user_ver.get(user_id, 0))


async def bump_user_version(r: aioredis.Redis | None, user_id: str) -> int | None:
    _mem_user_ver[user_id] = _mem_user_ver.get(user_id, 0) + 1
    if r is None:
        return _mem_user_ver[user_id]
    try:
        return int(await r.incr(f"{USER_VER_PREFIX}{user_id}"))
    except aioredis.RedisError:
        return _mem_user_ver[user_id]


def search_cache_key(idx_version: str, payload: dict) -> str:
    return f"cm:search:{idx_version}:{_hash_payload(payload)}"


def recs_cache_key(user_id: str, idx_version: str, user_version: str, limit: int, filters_dict: dict) -> str:
    return f"cm:recs:{user_id}:{idx_version}:{user_version}:{_hash_payload({'limit': limit, 'filters': filters_dict})}"


async def get_cached_json(r: aioredis.Redis | None, key: str) -> dict | None:
    if r is None:
        return _mem_get_json(key)
    try:
        raw = await r.get(key)
        if raw:
            return orjson.loads(raw)
        return None
    except aioredis.RedisError:
        return _mem_get_json(key)


async def set_cached_json(r: aioredis.Redis | None, key: str, value: dict, ttl_s: int = 300) -> None:
    if r is None:
        _mem_set_json(key, value, ttl_s)
        return
    try:
        await r.set(key, orjson.dumps(value), ex=ttl_s)
    except aioredis.RedisError:
        _mem_set_json(key, value, ttl_s)


async def get_cached_vec(r: aioredis.Redis | None, key: str) -> np.ndarray | None:
    if r is None:
        return _mem_get_vec(key)
    try:
        raw = await r.get(key)
        if raw:
            return np.frombuffer(raw, dtype=np.float32)
        return None
    except aioredis.RedisError:
        return _mem_get_vec(key)


async def set_cached_vec(r: aioredis.Redis | None, key: str, vec: np.ndarray, ttl_s: int = 86400) -> None:
    if r is None:
        _mem_set_vec(key, vec, ttl_s)
        return
    try:
        await r.set(key, vec.astype(np.float32).tobytes(), ex=ttl_s)
    except aioredis.RedisError:
        _mem_set_vec(key, vec, ttl_s)


async def mark_expired(r: aioredis.Redis | None, job_ids: list[int], ttl_s: int = 600) -> None:
    if not job_ids:
        return
    exp = time.monotonic() + ttl_s
    for jid in job_ids:
        _mem_expired[jid] = exp
    try:
        async with _client(r) as client:
            if client is None:
                return
            await client.sadd(EXPIRED_IDS_KEY, *(str(j) for j in job_ids))
            await client.expire(EXPIRED_IDS_KEY, ttl_s)
    except aioredis.RedisError:
        pass


async def get_expired_ids(r: aioredis.Redis | None) -> set[int]:
    now = time.monotonic()
    for jid in [k for k, exp in _mem_expired.items() if exp <= now]:
        _mem_expired.pop(jid, None)
    if r is None:
        return set(_mem_expired)
    try:
        members = await r.smembers(EXPIRED_IDS_KEY)
        return {int(m) for m in members}
    except aioredis.RedisError:
        return set(_mem_expired)
