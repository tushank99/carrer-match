"""User-facing endpoints: profiles, recommendations, interactions, explanations, agent."""
from typing import Literal

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app.agent import run_agent
from app.db import pool
from app.profiles import create_user, explain_match, pdf_to_text
from app.recommend import recommend
from app.retrieval import Filters

router = APIRouter(prefix="/v1")


class UserIn(BaseModel):
    name: str | None = None
    resume_text: str = Field(..., min_length=50)


@router.post("/users")
async def create_user_json(body: UserIn):
    return await create_user(body.resume_text, body.name)


@router.post("/users/upload")
async def create_user_pdf(file: UploadFile = File(...), name: str | None = Form(None)):
    data = await file.read()
    if len(data) > 5_000_000:
        raise HTTPException(413, "resume too large (max 5MB)")
    text = pdf_to_text(data) if file.filename.lower().endswith(".pdf") else data.decode("utf-8", "ignore")
    if len(text) < 50:
        raise HTTPException(422, "could not extract text from resume")
    return await create_user(text, name)


@router.get("/users/{user_id}")
async def get_user(user_id: str):
    async with pool().connection() as conn:
        u = await (await conn.execute("SELECT id, name, profile, created_at FROM users WHERE id=%s",
                                      (user_id,))).fetchone()
    if not u:
        raise HTTPException(404, "user not found")
    return u


class RecRequest(BaseModel):
    limit: int = Field(10, ge=1, le=50)
    filters: Filters = Filters()


@router.post("/users/{user_id}/recommendations")
async def recommendations(user_id: str, body: RecRequest = RecRequest()):
    try:
        return await recommend(user_id, body.limit, body.filters)
    except KeyError:
        raise HTTPException(404, "user not found") from None


class InteractionIn(BaseModel):
    user_id: str
    job_id: int
    kind: Literal["click", "save", "apply", "dismiss"]


@router.post("/interactions")
async def log_interaction(body: InteractionIn):
    async with pool().connection() as conn:
        await conn.execute("INSERT INTO interactions (user_id, job_id, kind) VALUES (%s,%s,%s)",
                           (body.user_id, body.job_id, body.kind))
        await conn.commit()
    return {"ok": True}


@router.get("/users/{user_id}/jobs/{job_id}/explain")
async def explain(user_id: str, job_id: int):
    try:
        return await explain_match(user_id, job_id)
    except KeyError:
        raise HTTPException(404, "user or job not found") from None


class ChatIn(BaseModel):
    user_id: str
    session_id: str = Field(..., min_length=1, max_length=100)
    message: str = Field(..., min_length=1, max_length=4000)


@router.post("/agent/chat")
async def agent_chat(body: ChatIn):
    try:
        return await run_agent(body.user_id, body.session_id, body.message)
    except KeyError:
        raise HTTPException(404, "user not found") from None
