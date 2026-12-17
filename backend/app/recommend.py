"""Stages 2–3: cross-encoder + XGBoost LambdaMART → personalisation (user vector, freshness decay, MMR, seen-filter)."""
import math
import time
from datetime import datetime, timezone

import numpy as np
from anyio import to_thread

from app.cache import get_cached_json, get_index_version, get_user_version, recs_cache_key, set_cached_json
from app.config import get_settings
from app.db import pool
from app.embeddings import job_text
from app.ltr import ltr_scores
from app.rerank import rerank_scores
from app.retrieval import Filters, retrieve

# Final blend weights (stage 3). Tuned by eye for the demo; the eval harness is where they get tuned properly.
W_RERANK, W_USER, W_FRESH = 0.6, 0.25, 0.15
FRESH_HALF_LIFE_DAYS = 21
MMR_LAMBDA = 0.75
POSITIVE = {"click": 0.5, "save": 1.0, "apply": 1.5}
LEVEL = {"intern": 0, "entry": 1, "mid": 2, "senior": 3, "lead": 4}
W_SENIORITY = 0.15  # penalty per level the job sits above the candidate


def seniority_gap(user_level: str | None, job_level: str) -> int:
    """How many levels the job is above the user (0 if at/below or unknown)."""
    if user_level not in LEVEL or job_level not in LEVEL:
        return 0
    return max(0, LEVEL[job_level] - LEVEL[user_level] - (1 if user_level == "intern" else 0))


def parse_vec(s: str | None) -> np.ndarray | None:
    return None if s is None else np.array(s.strip("[]").split(","), dtype=np.float32)


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n else v


async def load_candidates(ids: list[int], need_emb: bool = True) -> dict[int, dict]:
    if not ids:
        return {}
    emb_col = ", embedding::text AS emb" if need_emb else ""
    async with pool().connection() as conn:
        rows = await (await conn.execute(
            f"""SELECT id, title, company, location, country, work_mode, seniority, skills, url,
                       left(description, 600) AS description, length(description) AS desc_len,
                       content_hash, coalesce(posted_at, first_seen_at) AS posted_at{emb_col}
                FROM jobs WHERE id = ANY(%s)""", (ids,))).fetchall()
    return {r["id"]: {**r, "emb": parse_vec(r["emb"]) if need_emb else None} for r in rows}


async def rerank(query: str, hits, k: int | None = None, use_ltr: bool = True,
                 need_emb: bool = True) -> tuple[list[dict], dict]:
    """Stage 2: cross-encoder on the top-k hits, then (if a model is trained) XGBoost LambdaMART over all features.
    `stage2_score` in [0, 1] is what later stages consume."""
    k = k or get_settings().rerank_k
    hits = hits[:k]
    jobs = await load_candidates([h.id for h in hits], need_emb=need_emb)
    cands = [{**jobs[h.id], "retrieval_score": h.score, "lexical_rank": h.lexical_rank, "dense_rank": h.dense_rank,
              "lexical_score": h.lexical_score, "dense_score": h.dense_score} for h in hits if h.id in jobs]
    t0 = time.perf_counter()
    texts = [job_text(c["title"], c["company"], c["location"], c["skills"], c["description"]) for c in cands]
    scores = await to_thread.run_sync(rerank_scores, query, texts)
    for c, s in zip(cands, scores):
        c["rerank_score"] = c["stage2_score"] = float(s)
    timings = {"rerank": round((time.perf_counter() - t0) * 1000, 2)}

    ltr = ltr_scores(query, cands) if use_ltr else None
    if ltr is not None:
        lo, hi = float(ltr.min()), float(ltr.max())
        for c, s in zip(cands, ltr):
            c["ltr_score"] = float(s)
            c["stage2_score"] = (float(s) - lo) / (hi - lo) if hi > lo else 0.5
        timings["ltr"] = round((time.perf_counter() - t0) * 1000 - timings["rerank"], 2)
    cands.sort(key=lambda c: -c["stage2_score"])
    return cands, timings


def freshness(posted_at: datetime | None) -> float:
    if not posted_at:
        return 0.5
    age = (datetime.now(timezone.utc) - posted_at).total_seconds() / 86400
    return math.exp(-math.log(2) * max(age, 0) / FRESH_HALF_LIFE_DAYS)


def mmr(cands: list[dict], k: int, lam: float = MMR_LAMBDA) -> list[dict]:
    """Maximal Marginal Relevance: trade relevance against similarity to already-picked jobs."""
    picked, pool_ = [], list(cands)
    while pool_ and len(picked) < k:
        def gain(c):
            sims = [float(c["emb"] @ p["emb"]) for p in picked if c["emb"] is not None and p["emb"] is not None]
            return lam * c["final_score"] - (1 - lam) * (max(sims) if sims else 0.0)
        best = max(pool_, key=gain)
        picked.append(best)
        pool_.remove(best)
    return picked


async def user_state(user_id: str) -> tuple[dict, np.ndarray | None, list[int]]:
    """Profile, personalised user vector (resume ⊕ positively-interacted jobs) and ids to hide."""
    async with pool().connection() as conn:
        u = await (await conn.execute(
            "SELECT id, name, profile, embedding::text AS emb FROM users WHERE id = %s", (user_id,))).fetchone()
        if not u:
            raise KeyError(user_id)
        inter = await (await conn.execute(
            """SELECT i.job_id, i.kind, j.embedding::text AS emb FROM interactions i JOIN jobs j ON j.id = i.job_id
               WHERE i.user_id = %s AND i.kind <> 'impression' ORDER BY i.created_at DESC LIMIT 200""",
            (user_id,))).fetchall()
    resume = parse_vec(u["emb"])
    hide = sorted({r["job_id"] for r in inter if r["kind"] in ("dismiss", "apply")})
    pos = [(POSITIVE[r["kind"]], parse_vec(r["emb"])) for r in inter if r["kind"] in POSITIVE and r["emb"]]
    vec = resume
    if resume is not None and pos:
        behaviour = _unit(sum(w * v for w, v in pos))
        vec = _unit(0.7 * resume + 0.3 * behaviour)
    return u, vec, hide


def profile_query(profile: dict) -> str:
    roles = ", ".join(profile.get("target_roles", [])[:3])
    skills = ", ".join(profile.get("skills", [])[:15])
    return f"{roles}. {profile.get('headline', '')}. Skills: {skills}".strip()


async def recommend(user_id: str, limit: int = 10, filters: Filters | None = None, redis=None) -> dict:
    t_all = time.perf_counter()
    s = get_settings()
    f = (filters or Filters()).model_copy()
    ckey = None
    if redis is not None:
        idx_ver = await get_index_version(redis)
        user_ver = await get_user_version(redis, user_id)
        ckey = recs_cache_key(user_id, idx_ver, user_ver, limit, f.model_dump(mode="json"))
        cached = await get_cached_json(redis, ckey)
        if cached is not None:
            ms = round((time.perf_counter() - t_all) * 1000, 2)
            return {**cached, "cached": True, "timings_ms": {"cache_hit": ms, "total": ms}}

    u, uvec, hide = await user_state(user_id)
    profile = u["profile"] or {}
    f.exclude_ids = sorted(set(f.exclude_ids or []) | set(hide))
    query = profile_query(profile)

    ret = await retrieve(query, uvec, f, "hybrid" if uvec is not None else "lexical")
    timings = {f"retrieve_{k}": v for k, v in ret.timings_ms.items()}
    cands, t = await rerank(query, ret.hits)
    timings.update(t)

    for c in cands:
        sim = float(c["emb"] @ uvec) if (c["emb"] is not None and uvec is not None) else 0.0
        c["user_sim"], c["freshness"] = sim, freshness(c["posted_at"])
        c["seniority_gap"] = seniority_gap(profile.get("seniority"), c["seniority"])
        c["final_score"] = (W_RERANK * c["stage2_score"] + W_USER * max(sim, 0) + W_FRESH * c["freshness"]
                            - W_SENIORITY * c["seniority_gap"])
    cands.sort(key=lambda c: -c["final_score"])
    top = mmr(cands, limit)

    async with pool().connection() as conn:
        async with conn.cursor() as cur:
            await cur.executemany("INSERT INTO interactions (user_id, job_id, kind) VALUES (%s, %s, 'impression')",
                                  [(user_id, c["id"]) for c in top])
        await conn.commit()
    timings["total"] = round((time.perf_counter() - t_all) * 1000, 2)
    payload = {
        "query": query,
        "timings_ms": timings,
        "results": [{**_out(c), "posted_at": c["posted_at"].isoformat() if c["posted_at"] else None} for c in top],
    }
    if redis is not None and ckey is not None:
        await set_cached_json(redis, ckey, payload, ttl_s=s.recs_cache_ttl_s)
    return {**payload, "cached": False}


def _out(c: dict) -> dict:
    return {k: c[k] for k in ("id", "title", "company", "location", "work_mode", "seniority", "skills", "url",
                              "posted_at")} | {
        "snippet": c["description"][:300],
        "scores": {k: round(c.get(k, 0.0), 4) for k in
                   ("retrieval_score", "rerank_score", "stage2_score", "user_sim", "freshness", "seniority_gap", "final_score")}}
