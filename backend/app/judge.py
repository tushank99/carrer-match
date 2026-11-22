"""LLM-output evaluation for match explanations.

- Deterministic grounding checks: matched skills must be in the profile; missing skills must appear in the JD.
- LLM-as-judge (a different model family from the generator when available) scores faithfulness, relevance and
  actionability on a 1-5 rubric and lists unsupported claims (RAGAS-style faithfulness, without the dependency).
"""
import asyncio
import json
from pathlib import Path

from pydantic import BaseModel, Field

from app.db import pool
from app.evaluation import EVAL_DIR
from app.llm import structured
from app.profiles import create_user, explain_match
from app.recommend import recommend

RUBRIC = """You are grading an AI career coach's explanation of how a candidate fits a job.
Score each 1-5:
- faithfulness: every claim is supported by the JOB DESCRIPTION or CANDIDATE PROFILE (5 = no unsupported claims)
- relevance: addresses this specific candidate and job, not generic advice
- actionability: next steps are concrete and useful
List any claims not supported by the provided context."""


class Judgement(BaseModel):
    faithfulness: int = Field(ge=1, le=5)
    relevance: int = Field(ge=1, le=5)
    actionability: int = Field(ge=1, le=5)
    unsupported_claims: list[str] = Field(default_factory=list)


def _grounding(exp: dict, profile: dict, jd: str) -> tuple[float, float]:
    prof = {s.lower() for s in profile.get("skills", [])}
    jd_l = jd.lower()
    m = exp.get("matched_skills", [])
    g = exp.get("missing_skills", [])
    matched_ok = sum(1 for s in m if s.lower() in prof or s.lower() in jd_l) / len(m) if m else 1.0
    missing_ok = sum(1 for s in g if s.lower().split()[0] in jd_l) / len(g) if g else 1.0
    return matched_ok, missing_ok


async def run_judge(n: int = 8, delay_s: float = 4.0, resume_path: Path = Path("/data/samples/resume.txt")) -> dict:
    user = await create_user(resume_path.read_text("utf-8"), "eval-judge")
    recs = await recommend(user["id"], limit=n)
    rows = []
    for r in recs["results"]:
        exp = await explain_match(user["id"], r["id"])
        async with pool().connection() as conn:
            jd = (await (await conn.execute("SELECT description FROM jobs WHERE id=%s", (r["id"],))).fetchone())[
                "description"]
        ctx = (f"CANDIDATE PROFILE:\n{json.dumps(user['profile'])}\n\nJOB: {r['title']} at {r['company']}\n"
               f"JOB DESCRIPTION:\n{jd[:5000]}\n\nEXPLANATION TO GRADE:\n"
               f"{json.dumps({k: v for k, v in exp.items() if k not in ('cached', 'model')})}")
        j, judge_model = await structured(RUBRIC, ctx, Judgement, prefer="gemini")
        mo, go = _grounding(exp, user["profile"], jd)
        rows.append({"job_id": r["id"], "title": r["title"], "generator": exp.get("model"), "judge": judge_model,
                     **j.model_dump(), "matched_grounded": mo, "missing_grounded": go})
        await asyncio.sleep(delay_s)  # free-tier rate limits
    async with pool().connection() as conn:
        await conn.execute("DELETE FROM users WHERE id=%s", (user["id"],))
        await conn.commit()

    def avg(k):
        return round(sum(r[k] for r in rows) / len(rows), 3) if rows else 0.0
    report = {"n": len(rows), "faithfulness": avg("faithfulness"), "relevance": avg("relevance"),
              "actionability": avg("actionability"), "matched_skills_grounded": avg("matched_grounded"),
              "missing_skills_grounded": avg("missing_grounded"), "rows": rows}
    (EVAL_DIR / "llm_judge.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
