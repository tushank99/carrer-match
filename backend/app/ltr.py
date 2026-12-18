"""Stage 2b — XGBoost LambdaMART (rank:ndcg) over hand-built features (cross-encoder score is one of them).

Trained on synthetic (query → posting) pairs: the generating posting is the positive, the other top-30
candidates for that query are (hard) negatives. Evaluated on a disjoint synthetic test set.
"""
import json
import logging
import math
import os
import re
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np

from app.ingest.skills import extract_skills

log = logging.getLogger(__name__)
MODEL_PATH = Path(os.getenv("LTR_MODEL_PATH", "/data/models/ltr.json"))
FEATURES = ["rerank", "rrf", "bm25", "bm25_rank", "dense", "dense_rank", "title_overlap", "skill_overlap",
            "skill_jaccard", "loc_match", "seniority_match", "freshness_days", "desc_len"]
_TOK = re.compile(r"[a-z0-9+#.]+")
_SEN = {"intern": r"\bintern", "entry": r"\b(junior|entry|graduate|fresher|new grad)", "senior": r"\bsenior|\bsr\b",
        "lead": r"\b(lead|staff|principal|manager|director|head)"}


def _toks(s: str) -> set[str]:
    return {t for t in _TOK.findall((s or "").lower()) if len(t) > 1}


def features(query: str, c: dict) -> list[float]:
    qt, qs = _toks(query), set(extract_skills(query))
    tt, js = _toks(c["title"]), set(c.get("skills") or [])
    loc = (c.get("location") or "").lower()
    q_sen = next((k for k, p in _SEN.items() if re.search(p, query.lower())), None)
    age = (datetime.now(timezone.utc) - c["posted_at"]).days if c.get("posted_at") else 365
    return [
        c.get("rerank_score", 0.0),
        c.get("retrieval_score", 0.0),
        c.get("lexical_score") or 0.0,
        math.log1p(c.get("lexical_rank") or 1000),
        c.get("dense_score") or 0.0,
        math.log1p(c.get("dense_rank") or 1000),
        len(qt & tt) / (len(tt) or 1),
        float(len(qs & js)),
        len(qs & js) / (len(qs | js) or 1),
        float(any(t in loc for t in qt if len(t) > 3)),
        -1.0 if q_sen is None else float(q_sen == c.get("seniority")),
        float(min(age, 365)),
        math.log1p(c["desc_len"] if c.get("desc_len") is not None else len(c.get("description") or "")),
    ]


@lru_cache
def _booster():
    if not MODEL_PATH.exists():
        return None
    import xgboost as xgb
    log.info("loading LTR model %s", MODEL_PATH)
    b = xgb.Booster()
    b.load_model(str(MODEL_PATH))
    return b


def ltr_available() -> bool:
    return _booster() is not None


def ltr_scores(query: str, cands: list[dict]) -> np.ndarray | None:
    b = _booster()
    if b is None or not cands:
        return None
    import xgboost as xgb
    return b.predict(xgb.DMatrix(np.array([features(query, c) for c in cands], dtype=np.float32)))


async def build_dataset(path: Path, k: int = 30) -> tuple[np.ndarray, np.ndarray, list[int], int]:
    from anyio import to_thread

    from app.embeddings import embed_query
    from app.evaluation import load_items
    from app.recommend import rerank
    from app.retrieval import Filters, retrieve

    X, y, groups, skipped = [], [], [], 0
    for it in await load_items(path):
        q = it["query"]
        res = await retrieve(q, await to_thread.run_sync(embed_query, q), Filters(), "hybrid", k=100)
        cands, _ = await rerank(q, res.hits, k=k, use_ltr=False)
        if not any(c["id"] == it["job_id"] for c in cands):
            skipped += 1  # positive not retrieved: nothing for the ranker to learn from this query
            continue
        for c in cands:
            X.append(features(q, c))
            y.append(int(c["id"] == it["job_id"]))
        groups.append(len(cands))
    return np.array(X, dtype=np.float32), np.array(y), groups, skipped


async def train(path: Path) -> dict:
    import xgboost as xgb

    X, y, groups, skipped = await build_dataset(path)
    qid = np.repeat(np.arange(len(groups)), groups)
    model = xgb.XGBRanker(objective="rank:ndcg", n_estimators=300, learning_rate=0.05, max_depth=4,
                          min_child_weight=2, subsample=0.8, colsample_bytree=0.9, eval_metric="ndcg@10")
    model.fit(X, y, qid=qid)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(MODEL_PATH))
    _booster.cache_clear()
    gain = model.get_booster().get_score(importance_type="gain")
    imp = sorted(((FEATURES[int(k[1:])], v) for k, v in gain.items()), key=lambda t: -t[1])
    info = {"queries": len(groups), "skipped_no_positive": skipped, "rows": int(len(y)),
            "importance": {k: round(v, 3) for k, v in imp}}
    (MODEL_PATH.parent / "ltr_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info
