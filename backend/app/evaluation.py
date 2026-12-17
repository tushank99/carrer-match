"""Eval harness.

1. gen:  sample live jobs, LLM writes a realistic job-seeker query per job → (query, relevant job id)
2. run:  for each pipeline variant compute recall@10/@100, MRR, NDCG@10, P50/P95 latency → ablation table
Single relevant doc per query, so NDCG@10 = 1/log2(rank+1) when rank ≤ 10.
"""
import asyncio
import json
import math
import random
import time
from pathlib import Path

from anyio import to_thread
from pydantic import BaseModel

from app.db import pool
from app.embeddings import embed_query
from app.llm import structured
from app.recommend import rerank
from app.retrieval import Filters, retrieve

EVAL_DIR = Path("/data/eval")
VARIANTS = ["bm25", "dense", "hybrid", "hybrid+rerank", "hybrid+rerank+ltr"]


class SynthQuery(BaseModel):
    query: str


async def generate(n: int = 50, seed: int = 7, delay_s: float = 2.1, name: str = "synthetic.jsonl",
                   skip: Path | None = None, boards: set[str] | None = None) -> Path:
    """`skip`: another set whose jobs must not be reused (keeps the LTR train set disjoint from the test set)."""
    async with pool().connection() as conn:
        rows = await (await conn.execute(
            "SELECT id, source, source_job_id, company_slug, title, company, location, seniority, skills, "
            "left(description, 2500) AS d FROM jobs WHERE expired_at IS NULL AND dup_of IS NULL "
            "AND embedding IS NOT NULL ORDER BY source, source_job_id")).fetchall()
    if boards:
        rows = [r for r in rows if r["source_job_id"] and r["company_slug"] in boards]
    if skip and skip.exists():
        used = {(j["source"], j["source_job_id"]) for j in map(json.loads, skip.read_text("utf-8").splitlines())
                if "source" in j}
        rows = [r for r in rows if (r["source"], r["source_job_id"]) not in used]
    random.Random(seed).shuffle(rows)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    out = EVAL_DIR / name
    with out.open("w", encoding="utf-8") as f:
        for r in rows[:n]:
            q, _ = await structured(
                "You are a job seeker typing into a job search engine. Given a posting, write ONE realistic search "
                "query (5-15 words) that this posting should satisfy. Describe the role, skills and location the "
                "seeker wants. Do NOT mention the company name or copy the exact title.",
                f"{r['title']} | {r['location']} | {r['seniority']} | skills: {r['skills']}\n\n{r['d']}",
                SynthQuery, fast=True)
            f.write(json.dumps({"query": q.query, "source": r["source"], "source_job_id": r["source_job_id"]}) + "\n")
            f.flush()
            await asyncio.sleep(delay_s)  # stay under Groq free-tier RPM
    return out


async def _rank(variant: str, query: str, target: int, include_archive: bool = False) -> tuple[int | None, float]:
    t0 = time.perf_counter()
    qvec = None if variant == "bm25" else await to_thread.run_sync(embed_query, query)
    mode = {"bm25": "lexical", "dense": "dense"}.get(variant, "hybrid")
    res = await retrieve(query, qvec, Filters(include_archive=include_archive), mode, k=100)
    ids = [h.id for h in res.hits]
    if variant.startswith("hybrid+rerank"):
        cands, _ = await rerank(query, res.hits, use_ltr=variant.endswith("ltr"), need_emb=False)
        head = [c["id"] for c in cands]
        ids = head + [i for i in ids if i not in set(head)]
    ms = (time.perf_counter() - t0) * 1000
    return (ids.index(target) + 1 if target in ids else None), ms


async def load_items(path: Path) -> list[dict]:
    """Resolve (source, source_job_id) to current live ids; postings that expired since generation are skipped."""
    raw = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    async with pool().connection() as conn:
        rows = await (await conn.execute(
            "SELECT id, source, source_job_id FROM jobs WHERE expired_at IS NULL AND dup_of IS NULL")).fetchall()
    ids = {(r["source"], r["source_job_id"]): r["id"] for r in rows}
    out = []
    for it in raw:
        jid = ids.get((it["source"], it["source_job_id"])) if "source" in it else it.get("job_id")
        if jid:
            out.append({**it, "job_id": jid})
    return out


def _pct(xs: list[float], p: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))] if xs else 0.0


async def run(path: Path | None = None, include_archive: bool = False) -> dict:
    path = path or EVAL_DIR / "synthetic.jsonl"
    items = await load_items(path)
    from app.ltr import ltr_available
    report = {}
    for v in VARIANTS:
        if v.endswith("ltr") and not ltr_available():
            continue
        ranks, lat = [], []
        for it in items:
            r, ms = await _rank(v, it["query"], it["job_id"], include_archive=include_archive)
            ranks.append(r)
            lat.append(ms)
        n = len(ranks)
        report[v] = {
            "recall@10": sum(1 for r in ranks if r and r <= 10) / n,
            "recall@100": sum(1 for r in ranks if r) / n,
            "mrr": sum(1 / r for r in ranks if r) / n,
            "ndcg@10": sum(1 / math.log2(r + 1) for r in ranks if r and r <= 10) / n,
            "p50_ms": _pct(lat, 50), "p95_ms": _pct(lat, 95),
        }
    lines = [f"Queries: {len(items)} (synthetic, 1 relevant job each)\n",
             "| variant | recall@10 | recall@100 | MRR | NDCG@10 | P50 ms | P95 ms |",
             "|---|---|---|---|---|---|---|"]
    for v, m in report.items():
        lines.append(f"| {v} | {m['recall@10']:.3f} | {m['recall@100']:.3f} | {m['mrr']:.3f} | {m['ndcg@10']:.3f} "
                     f"| {m['p50_ms']:.0f} | {m['p95_ms']:.0f} |")
    if "bm25" in report and report["bm25"]["ndcg@10"] > 0:
        best_v = max((k for k in report if not k.startswith("_")), key=lambda k: report[k]["ndcg@10"])
        lift = (report[best_v]["ndcg@10"] - report["bm25"]["ndcg@10"]) / report["bm25"]["ndcg@10"] * 100
        lines.append(f"\nBest variant `{best_v}` NDCG@10 lift over `bm25` baseline: +{lift:.1f}%")
    (EVAL_DIR / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    report["_table"] = "\n".join(lines)
    return report
