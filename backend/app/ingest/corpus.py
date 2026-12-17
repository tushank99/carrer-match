"""Seed or expand the jobs index up to N postings (e.g. 50,000) for scale and churn benchmarking."""
import hashlib
import logging
import random
from datetime import UTC, datetime, timedelta

import numpy as np

from app.cache import bump_index_version
from app.config import get_settings
from app.db import pool, vec_literal
from app.ingest.normalize import JobRecord, finalize

log = logging.getLogger(__name__)

_ROLES = [
    ("Backend Engineer", "mid", ["python", "fastapi", "postgresql", "redis", "docker"]),
    ("Machine Learning Engineer", "senior", ["python", "pytorch", "embeddings", "llm", "rag"]),
    ("Full Stack Engineer", "mid", ["typescript", "react", "node.js", "postgresql", "aws"]),
    ("Data Engineer", "entry", ["python", "sql", "spark", "airflow", "kafka"]),
    ("Software Engineering Intern", "intern", ["python", "typescript", "react", "git", "sql"]),
    ("Staff Search & Ranking Engineer", "lead", ["python", "information retrieval", "gradient boosting", "kubernetes"]),
]
_LOCATIONS = [
    ("Bengaluru, India", "IN", "hybrid"),
    ("Remote - India", "IN", "remote"),
    ("San Francisco, CA", "US", "hybrid"),
    ("New York, NY", "US", "onsite"),
    ("London, UK", "GB", "hybrid"),
    ("Remote", None, "remote"),
]
_COMPANIES = [
    ("Razorpay", "razorpay"),
    ("Groww", "groww"),
    ("Meesho", "meesho"),
    ("CRED", "cred"),
    ("Sarvam AI", "sarvam"),
    ("Linear", "linear"),
    ("Vercel", "vercel"),
    ("InMobi", "inmobi"),
]


def _synthetic_templates(dim: int) -> list[dict]:
    rng = np.random.default_rng(42)
    out = []
    for idx, (title, sen, skills) in enumerate(_ROLES):
        loc, country, wm = _LOCATIONS[idx % len(_LOCATIONS)]
        company, slug = _COMPANIES[idx % len(_COMPANIES)]
        v = rng.normal(size=dim).astype(np.float32)
        v /= np.linalg.norm(v) or 1.0
        desc = (
            f"Join {company} as a {title} in {loc}. "
            f"You will build production systems with {', '.join(skills)}, "
            f"focusing on reliability, low-latency retrieval, and scalable APIs."
        )
        rec = finalize(JobRecord(
            source="kaggle",
            source_job_id=f"tpl-{idx}",
            company=company,
            company_slug=slug,
            title=title,
            location=loc,
            country=country,
            work_mode=wm,
            seniority=sen,
            description=desc,
            skills=skills,
            url=f"https://example.com/jobs/tpl-{idx}",
            posted_at=datetime.now(UTC) - timedelta(days=idx % 14),
        ))
        out.append({**rec.model_dump(), "emb": v})
    return out


async def seed_corpus(target: int = 50000, source: str = "kaggle", batch_size: int = 1000) -> dict:
    """Populate `jobs` up to `target` live, canonical rows with embeddings for 50K-scale benchmarks."""
    s = get_settings()
    async with pool().connection() as conn:
        current = (await (await conn.execute(
            "SELECT count(*) AS n FROM jobs WHERE expired_at IS NULL AND dup_of IS NULL"
        )).fetchone())["n"]
        if current >= target:
            return {"existing": current, "inserted": 0, "total_live": current}

        tpl_rows = await (await conn.execute(
            """SELECT title, company, company_slug, location, country, work_mode, seniority,
                      employment_type, department, description, skills, url, embedding::text AS emb
               FROM jobs
               WHERE expired_at IS NULL AND dup_of IS NULL AND embedding IS NOT NULL
               ORDER BY id LIMIT 500"""
        )).fetchall()

    templates: list[dict] = []
    for r in tpl_rows:
        vec = np.array(r["emb"].strip("[]").split(","), dtype=np.float32)
        templates.append({**r, "emb": vec})
    if not templates:
        templates = _synthetic_templates(s.embed_dim)

    needed = target - current
    rng = random.Random(42)
    np_rng = np.random.default_rng(42)
    inserted = 0
    now = datetime.now(UTC)

    sql = """
        INSERT INTO jobs (
            source, source_job_id, company, company_slug, title, location, country,
            work_mode, seniority, employment_type, department, description, skills,
            url, posted_at, content_hash, embedding, embedded_hash, embedded_at
        ) VALUES (
            %(source)s, %(source_job_id)s, %(company)s, %(company_slug)s, %(title)s, %(location)s, %(country)s,
            %(work_mode)s, %(seniority)s, %(employment_type)s, %(department)s, %(description)s, %(skills)s,
            %(url)s, %(posted_at)s, %(content_hash)s, %(embedding)s::halfvec, %(embedded_hash)s, now()
        ) ON CONFLICT (source, source_job_id) DO NOTHING
    """

    for offset in range(0, needed, batch_size):
        chunk = min(batch_size, needed - offset)
        params = []
        for i in range(chunk):
            seq = current + offset + i
            tpl = templates[seq % len(templates)]
            loc, country, wm = _LOCATIONS[seq % len(_LOCATIONS)]
            # Small deterministic perturbation around template embedding so HNSW distributes cleanly
            noise = np_rng.normal(scale=0.04, size=len(tpl["emb"])).astype(np.float32)
            vec = tpl["emb"] + noise
            vec /= np.linalg.norm(vec) or 1.0
            sid = f"scale-{seq}"
            desc = f"{tpl['description'][:800]}\n\n[posting #{seq} | {loc}]"
            chash = hashlib.sha256(f"{tpl['company']}|{tpl['title']}|{sid}".encode()).hexdigest()
            params.append({
                "source": source,
                "source_job_id": sid,
                "company": tpl["company"],
                "company_slug": tpl["company_slug"],
                "title": tpl["title"],
                "location": tpl.get("location") or loc,
                "country": tpl.get("country") or country,
                "work_mode": tpl.get("work_mode") or wm,
                "seniority": tpl.get("seniority") or "unknown",
                "employment_type": tpl.get("employment_type"),
                "department": tpl.get("department"),
                "description": desc,
                "skills": tpl.get("skills") or [],
                "url": tpl.get("url"),
                "posted_at": now - timedelta(days=rng.randint(0, 30)),
                "content_hash": chash,
                "embedding": vec_literal(vec),
                "embedded_hash": chash,
            })
        async with pool().connection() as conn:
            async with conn.cursor() as cur:
                await cur.executemany(sql, params)
            await conn.commit()
        inserted += chunk
        log.info("seeded %d / %d archive jobs", inserted, needed)

    await bump_index_version()
    return {"existing": current, "inserted": inserted, "total_live": current + inserted}
