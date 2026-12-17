"""Operational CLI: python -m app.cli <command>"""
import asyncio
import json
import logging

import typer

from app.config import get_settings
from app.db import close_pool, open_pool

app = typer.Typer(no_args_is_help=True)
logging.basicConfig(level=get_settings().log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def _run(coro_fn):
    async def wrapper():
        await open_pool(min_size=1, max_size=10)
        try:
            return await coro_fn()
        finally:
            await close_pool()
    return asyncio.run(wrapper())


@app.command()
def migrate():
    """Apply pending SQL migrations."""
    from app.migrate import run_migrations
    applied = _run(run_migrations)
    typer.echo(f"applied: {applied or 'none (up to date)'}")


@app.command()
def ingest(source: str = typer.Option("all", help="greenhouse|lever|ashby|all"),
           board: list[str] = typer.Option(None, help="restrict to these board tokens")):
    """Fetch, upsert, expire and dedupe."""
    from app.ingest import pipeline as p

    async def go():
        if source == "all":
            res = await p.ingest_all()
        else:
            res = [await p.ingest_boards(source, board)]
            await p.dedupe()
        for r in res:
            typer.echo(f"{r.source}: boards ok={r.boards_ok} failed={r.boards_failed} seen={r.jobs_seen} "
                       f"new={r.jobs_new} updated={r.jobs_updated} expired={r.jobs_expired}")
            for e in r.errors[:5]:
                typer.echo(f"  error: {e}")
    _run(go)


@app.command()
def embed(max_batches: int = typer.Option(None)):
    """Embed new/changed postings only."""
    from app.ingest.pipeline import embed_pending
    n = _run(lambda: embed_pending(max_batches=max_batches))
    typer.echo(f"embedded {n} rows")


@app.command()
def dedupe():
    from app.ingest.pipeline import dedupe as d
    typer.echo(f"marked {_run(d)} duplicates")


@app.command()
def search(query: str, mode: str = "hybrid", limit: int = 10, location: str = None):
    """Quick retrieval check from the terminal."""
    from app.embeddings import embed_query
    from app.retrieval import Filters, hydrate, retrieve

    async def go():
        qvec = embed_query(query) if mode != "lexical" else None
        res = await retrieve(query, qvec, Filters(location=location), mode)  # type: ignore[arg-type]
        rows = await hydrate([h.id for h in res.hits[:limit]])
        for h in res.hits[:limit]:
            r = rows[h.id]
            typer.echo(f"{h.score:.4f}  L{h.lexical_rank or '-':>4} D{h.dense_rank or '-':>4}  "
                       f"{r['title'][:60]:<60} | {r['company']} | {r['location']}")
        typer.echo(json.dumps(res.timings_ms))
    _run(go)


@app.command("eval-gen")
def eval_gen(n: int = 50, name: str = "synthetic.jsonl", skip: str = typer.Option(None, help="set to stay disjoint from"),
             boards_file: str = typer.Option(None, help="only jobs from boards in this companies yaml")):
    """Generate synthetic (query, relevant job) pairs with the LLM."""
    from pathlib import Path

    import yaml

    from app.evaluation import EVAL_DIR, generate
    boards = None
    if boards_file:
        boards = {t for src in (yaml.safe_load(open(boards_file, encoding="utf-8")) or {}).values() for t in src}
    out = _run(lambda: generate(n, name=name, skip=EVAL_DIR / skip if skip else None, boards=boards))
    typer.echo(f"wrote {out}")


@app.command("seed-corpus")
def seed_corpus_cmd(target: int = typer.Option(50000, help="Target number of live job postings"),
                    source: str = typer.Option("kaggle", help="Source tag for seeded archive rows")):
    """Seed up to N (default 50K) postings with embeddings for scale and churn benchmarks."""
    from app.ingest.corpus import seed_corpus
    typer.echo(json.dumps(_run(lambda: seed_corpus(target=target, source=source)), indent=2))


@app.command("eval")
def eval_run(name: str = "synthetic.jsonl",
             include_archive: bool = typer.Option(False, help="Include archive/50K corpus rows"),
             min_ndcg: float = typer.Option(0.0, help="CI gate: exit 1 if best variant NDCG@10 is below this")):
    """Ablation: bm25 vs dense vs hybrid vs +rerank vs +LTR."""
    from app.evaluation import EVAL_DIR, run
    report = _run(lambda: run(EVAL_DIR / name, include_archive=include_archive))
    typer.echo(report["_table"])
    best = max(v["ndcg@10"] for k, v in report.items() if not k.startswith("_"))
    if best < min_ndcg:
        typer.echo(f"FAIL: NDCG@10 {best:.3f} below gate {min_ndcg}")
        raise typer.Exit(1)


@app.command("train-ltr")
def train_ltr(name: str = "train.jsonl"):
    """Train the XGBoost LambdaMART ranker on a synthetic train set."""
    from app.evaluation import EVAL_DIR
    from app.ltr import train
    typer.echo(json.dumps(_run(lambda: train(EVAL_DIR / name)), indent=2))


@app.command()
def churn(duration: int = 120, events_per_hour: int = 3600, qps: float = 4.0):
    """Replay add/update/expire events while querying; report latency under write load."""
    from app.churn import simulate
    typer.echo(json.dumps(_run(lambda: simulate(duration, events_per_hour, qps)), indent=2))


@app.command()
def judge(n: int = 8, min_faithfulness: float = typer.Option(0.0, help="CI gate on judge faithfulness (1-5)")):
    """LLM-as-judge + grounding checks on match explanations."""
    from app.judge import run_judge
    r = _run(lambda: run_judge(n))
    typer.echo(json.dumps({k: v for k, v in r.items() if k != "rows"}, indent=2))
    if r["faithfulness"] < min_faithfulness:
        typer.echo(f"FAIL: faithfulness {r['faithfulness']} below gate {min_faithfulness}")
        raise typer.Exit(1)


if __name__ == "__main__":
    app()
