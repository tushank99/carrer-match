"""Basic abuse protection for a public demo: per-IP rate limits, a global daily LLM budget, per-user tokens.

All counters live in Redis (fixed windows). If Redis is down we fail open and log, rather than take the site down.
"""
import hashlib
import hmac
import logging
import secrets
import time
from datetime import datetime, timezone

import redis.asyncio as aioredis
from fastapi import Depends, HTTPException, Request

from app.config import get_settings
from app.db import pool

log = logging.getLogger(__name__)


def client_ip(request: Request) -> str:
    """Behind Caddy (TRUST_PROXY=true) use the left-most X-Forwarded-For entry; otherwise the socket peer."""
    if get_settings().trust_proxy:
        fwd = request.headers.get("x-forwarded-for")
        if fwd:
            return fwd.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


async def _hit(r: aioredis.Redis, key: str, window_s: int) -> int:
    pipe = r.pipeline()
    pipe.incr(key)
    pipe.expire(key, window_s, nx=True)
    n, _ = await pipe.execute()
    return int(n)


def rate_limit(name: str, limit: int, window_s: int):
    """FastAPI dependency: at most `limit` requests per `window_s` per client IP for this route group."""
    async def dep(request: Request):
        ip = client_ip(request)
        bucket = int(time.time() // window_s)
        try:
            n = await _hit(request.app.state.redis, f"rl:{name}:{ip}:{bucket}", window_s)
        except aioredis.RedisError:
            log.warning("redis unavailable; rate limit %s not enforced", name)
            return
        if n > limit:
            raise HTTPException(429, f"Too many requests. Limit is {limit} per {window_s // 60 or window_s} "
                                     f"{'min' if window_s >= 60 else 's'}; please slow down.",
                                headers={"Retry-After": str(window_s - int(time.time()) % window_s)})
    return Depends(dep)


async def _llm_budget(request: Request):
    """Global cap on LLM-backed requests per UTC day, so the free Groq/Gemini quota can't be drained."""
    limit = get_settings().llm_daily_request_limit
    day = datetime.now(timezone.utc).strftime("%Y%m%d")
    try:
        n = await _hit(request.app.state.redis, f"llm:day:{day}", 86400 + 3600)
    except aioredis.RedisError:
        return
    if n > limit:
        raise HTTPException(503, "The AI features have hit today's free usage limit. Search still works; "
                                 "please try AI features again tomorrow.")


llm_budget = Depends(_llm_budget)


# ---------------------------------------------------------------- per-user tokens
def new_token() -> str:
    return secrets.token_urlsafe(32)


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def _bearer(request: Request) -> str:
    auth = request.headers.get("authorization", "")
    if not auth.lower().startswith("bearer "):
        raise HTTPException(401, "Missing access token")
    return auth[7:].strip()


async def check_user(user_id: str, request: Request) -> None:
    """Only the holder of the token issued at sign-up may read or act as this user."""
    token = _bearer(request)
    async with pool().connection() as conn:
        row = await (await conn.execute("SELECT token_hash FROM users WHERE id = %s", (user_id,))).fetchone()
    if not row or not row["token_hash"] or not hmac.compare_digest(row["token_hash"], hash_token(token)):
        raise HTTPException(403, "Invalid access token for this user")
