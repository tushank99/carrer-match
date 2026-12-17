"""Resume → structured profile (LLM) + resume embedding; per-job match explanations (LLM, cached)."""
import hashlib
import io
import json
from typing import Literal

import orjson
from anyio import to_thread
from pydantic import BaseModel, Field

from app.db import pool, vec_literal
from app.embeddings import embed_passages
from app.ingest.skills import extract_skills
from app.llm import structured
from app.security import hash_token, new_token


class Profile(BaseModel):
    headline: str = Field(description="one-line professional headline")
    target_roles: list[str] = Field(description="2-4 job titles this person should apply for")
    skills: list[str] = Field(description="technical skills, lowercase")
    years_experience: float = Field(ge=0, le=50)
    seniority: Literal["intern", "entry", "mid", "senior", "lead"]
    preferred_locations: list[str] = Field(default_factory=list)
    summary: str = Field(description="2-3 sentence summary of strengths")


class MatchExplanation(BaseModel):
    fit_score: int = Field(ge=0, le=100)
    fit_summary: str = Field(description="2-3 sentences, why this job fits or doesn't, grounded in the JD")
    matched_skills: list[str]
    missing_skills: list[str] = Field(description="skills the JD asks for that the candidate lacks")
    seniority_fit: Literal["under-qualified", "good match", "over-qualified"]
    next_steps: list[str] = Field(description="1-3 concrete actions to improve chances")


def pdf_to_text(data: bytes) -> str:
    from pypdf import PdfReader
    return "\n".join((p.extract_text() or "") for p in PdfReader(io.BytesIO(data)).pages).strip()


async def create_user(resume_text: str, name: str | None = None) -> dict:
    profile, _ = await structured(
        "You extract a structured candidate profile from a resume. Use only facts in the resume.",
        resume_text[:12000], Profile)
    # union LLM skills with deterministic taxonomy matches so skill filters/features stay consistent
    profile.skills = sorted({s.lower() for s in profile.skills} | set(extract_skills(resume_text)))
    emb_text = f"{', '.join(profile.target_roles)}\n{profile.headline}\nSkills: {', '.join(profile.skills)}\n" \
               f"{profile.summary}\n{resume_text[:1000]}"
    vec = (await to_thread.run_sync(embed_passages, [emb_text]))[0]
    token = new_token()
    async with pool().connection() as conn:
        row = await (await conn.execute(
            "INSERT INTO users (name, resume_text, profile, embedding, token_hash) "
            "VALUES (%s, %s, %s, %s::halfvec, %s) RETURNING id",
            (name, resume_text, orjson.dumps(profile.model_dump()).decode(), vec_literal(vec), hash_token(token))
        )).fetchone()
        await conn.commit()
    # token is shown once; only its hash is stored
    return {"id": str(row["id"]), "token": token, "profile": profile.model_dump()}


def _h(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


async def explain_match(user_id: str, job_id: int) -> dict:
    async with pool().connection() as conn:
        u = await (await conn.execute("SELECT profile FROM users WHERE id=%s", (user_id,))).fetchone()
        j = await (await conn.execute(
            "SELECT title, company, location, seniority, skills, description, content_hash FROM jobs WHERE id=%s",
            (job_id,))).fetchone()
        if not u or not j:
            raise KeyError("user or job not found")
        ph = _h(u["profile"])
        cached = await (await conn.execute(
            "SELECT payload, model FROM explanations WHERE user_id=%s AND job_id=%s AND profile_hash=%s "
            "AND job_hash=%s", (user_id, job_id, ph, j["content_hash"]))).fetchone()
    if cached:
        return {**cached["payload"], "cached": True, "model": cached["model"]}

    p = u["profile"]
    overlap = sorted(set(p.get("skills", [])) & set(j["skills"]))
    prompt = (f"CANDIDATE PROFILE:\n{json.dumps(p)}\n\nJOB: {j['title']} at {j['company']} ({j['location']}), "
              f"seniority={j['seniority']}\nJob skills (extracted): {j['skills']}\n"
              f"Deterministic skill overlap: {overlap}\n\nJOB DESCRIPTION:\n{j['description'][:5000]}")
    exp, model = await structured(
        "You are a career coach. Explain how well the candidate fits the job. Only cite skills/requirements that "
        "appear in the job description or profile; never invent requirements.", prompt, MatchExplanation)
    async with pool().connection() as conn:
        await conn.execute(
            """INSERT INTO explanations (user_id, job_id, profile_hash, job_hash, payload, model)
               VALUES (%s,%s,%s,%s,%s,%s) ON CONFLICT (user_id, job_id) DO UPDATE SET
               profile_hash=EXCLUDED.profile_hash, job_hash=EXCLUDED.job_hash, payload=EXCLUDED.payload,
               model=EXCLUDED.model, created_at=now()""",
            (user_id, job_id, ph, j["content_hash"], orjson.dumps(exp.model_dump()).decode(), model))
        await conn.commit()
    return {**exp.model_dump(), "cached": False, "model": model}
