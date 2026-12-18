"""User-facing endpoints: profiles, recommendations, interactions, explanations, agent.

Every user-scoped route requires `Authorization: Bearer <token>` (issued once at sign-up) and is rate-limited per IP.
LLM-backed routes also count against the global daily LLM budget.
"""
import asyncio
from typing import Literal

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field

from app.agent import run_agent
from app.cache import bump_user_version
from app.config import get_settings
from app.db import pool
from app.profiles import create_user, explain_match, pdf_to_text
from app.recommend import recommend
from app.retrieval import Filters
from app.security import check_user, llm_budget, rate_limit

router = APIRouter(prefix="/v1")
MAX_RESUME_BYTES = 5_000_000
_upload_sem: asyncio.Semaphore | None = None


def _get_upload_sem() -> asyncio.Semaphore:
    global _upload_sem
    if _upload_sem is None:
        _upload_sem = asyncio.Semaphore(get_settings().max_concurrent_uploads)
    return _upload_sem


class UserIn(BaseModel):
    name: str | None = Field(None, max_length=100)
    resume_text: str = Field(..., min_length=50, max_length=30000)


@router.post("/users", dependencies=[rate_limit("signup", 5, 3600), llm_budget])
async def create_user_json(body: UserIn):
    async with _get_upload_sem():
        return await create_user(body.resume_text, body.name)


@router.post("/users/upload", dependencies=[rate_limit("signup", 5, 3600), llm_budget])
async def create_user_pdf(file: UploadFile = File(...), name: str | None = Form(None)):
    data = await file.read(MAX_RESUME_BYTES + 1)
    if len(data) > MAX_RESUME_BYTES:
        raise HTTPException(413, "resume too large (max 5MB)")
    async with _get_upload_sem():
        try:
            text = pdf_to_text(data) if (file.filename or "").lower().endswith(".pdf") else data.decode("utf-8", "ignore")
        except Exception:
            raise HTTPException(422, "could not read that PDF") from None
        finally:
            del data
        if len(text) < 50:
            raise HTTPException(422, "could not extract text from resume")
        return await create_user(text[:30000], (name or "")[:100] or None)


@router.get("/users/{user_id}", dependencies=[rate_limit("read", 120, 60)])
async def get_user(user_id: str, request: Request):
    await check_user(user_id, request)
    async with pool().connection() as conn:
        u = await (await conn.execute("SELECT id, name, profile, created_at FROM users WHERE id=%s",
                                      (user_id,))).fetchone()
    if not u:
        raise HTTPException(404, "user not found")
    return u


class RecRequest(BaseModel):
    limit: int = Field(10, ge=1, le=50)
    filters: Filters = Filters()


@router.post("/users/{user_id}/recommendations", dependencies=[rate_limit("recs", 30, 60)])
async def recommendations(user_id: str, request: Request, body: RecRequest = RecRequest()):
    await check_user(user_id, request)
    try:
        return await recommend(user_id, body.limit, body.filters, redis=getattr(request.app.state, "redis", None))
    except KeyError:
        raise HTTPException(404, "user not found") from None


class InteractionIn(BaseModel):
    user_id: str
    job_id: int
    kind: Literal["click", "save", "apply", "dismiss"]


@router.post("/interactions", dependencies=[rate_limit("interact", 120, 60)])
async def log_interaction(body: InteractionIn, request: Request):
    await check_user(body.user_id, request)
    async with pool().connection() as conn:
        await conn.execute("INSERT INTO interactions (user_id, job_id, kind) VALUES (%s,%s,%s)",
                           (body.user_id, body.job_id, body.kind))
        await conn.commit()
    await bump_user_version(getattr(request.app.state, "redis", None), body.user_id)
    return {"ok": True}


@router.get("/users/{user_id}/saved", dependencies=[rate_limit("read", 120, 60)])
async def list_saved(user_id: str, request: Request):
    await check_user(user_id, request)
    async with pool().connection() as conn:
        rows = await (await conn.execute(
            """SELECT j.id, j.title, j.company, j.location, j.country, j.work_mode, j.seniority,
                      j.skills, j.url, coalesce(j.posted_at, j.first_seen_at) AS posted_at,
                      left(j.description, 400) AS snippet, s.saved_at
               FROM (
                   SELECT job_id, max(created_at) AS saved_at
                   FROM interactions
                   WHERE user_id = %s AND kind = 'save'
                   GROUP BY job_id
               ) s
               JOIN jobs j ON j.id = s.job_id
               WHERE j.expired_at IS NULL
               ORDER BY s.saved_at DESC""",
            (user_id,),
        )).fetchall()
    return {"results": rows, "saved_ids": [r["id"] for r in rows]}


@router.delete("/users/{user_id}/saved/{job_id}", dependencies=[rate_limit("interact", 120, 60)])
async def unsave_job(user_id: str, job_id: int, request: Request):
    await check_user(user_id, request)
    async with pool().connection() as conn:
        await conn.execute(
            "DELETE FROM interactions WHERE user_id = %s AND job_id = %s AND kind = 'save'",
            (user_id, job_id),
        )
        await conn.commit()
    await bump_user_version(getattr(request.app.state, "redis", None), user_id)
    return {"ok": True}


@router.get("/users/{user_id}/jobs/{job_id}/explain", dependencies=[rate_limit("explain", 30, 3600), llm_budget])
async def explain(user_id: str, job_id: int, request: Request):
    await check_user(user_id, request)
    try:
        return await explain_match(user_id, job_id)
    except KeyError:
        raise HTTPException(404, "user or job not found") from None


class ChatIn(BaseModel):
    user_id: str
    session_id: str = Field(..., min_length=1, max_length=100)
    message: str = Field(..., min_length=1, max_length=2000)


@router.post("/agent/chat", dependencies=[rate_limit("agent", 20, 3600), llm_budget])
async def agent_chat(body: ChatIn, request: Request):
    await check_user(body.user_id, request)
    try:
        return await run_agent(body.user_id, body.session_id, body.message)
    except KeyError:
        raise HTTPException(404, "user not found") from None
