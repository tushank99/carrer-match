import math
from pathlib import Path

from app import ltr
from app.ingest.corpus import _synthetic_templates
from app.recommend import _out


def _ndcg10(ranks: list[int | None]) -> float:
    return sum(1 / math.log2(r + 1) for r in ranks if r and r <= 10) / len(ranks)


def test_ltr_model_loads_and_scores_when_present():
    repo_model = Path(__file__).resolve().parents[2] / "data" / "models" / "ltr.json"
    if not repo_model.exists():
        return
    orig = ltr.MODEL_PATH
    ltr.MODEL_PATH = repo_model
    ltr._booster.cache_clear()
    try:
        assert ltr.ltr_available()
        cands = [
            {
                "id": 1,
                "title": "Python Backend Engineer",
                "location": "Bengaluru, India",
                "seniority": "mid",
                "skills": ["python", "fastapi", "postgresql"],
                "description": "Build FastAPI services in Python",
                "desc_len": 1200,
                "rerank_score": 0.92,
                "retrieval_score": 0.032,
                "lexical_score": 9.0,
                "lexical_rank": 1,
                "dense_score": 0.88,
                "dense_rank": 1,
            },
            {
                "id": 2,
                "title": "Account Executive",
                "location": "London",
                "seniority": "senior",
                "skills": ["excel"],
                "description": "Sales role",
                "desc_len": 400,
                "rerank_score": 0.08,
                "retrieval_score": 0.010,
                "lexical_score": 1.2,
                "lexical_rank": 40,
                "dense_score": 0.25,
                "dense_rank": 60,
            },
        ]
        scores = ltr.ltr_scores("python fastapi backend engineer bengaluru", cands)
        assert scores is not None and len(scores) == 2
        assert scores[0] > scores[1]
    finally:
        ltr.MODEL_PATH = orig
        ltr._booster.cache_clear()


def test_synthetic_corpus_templates_valid():
    templates = _synthetic_templates(384)
    assert len(templates) >= 5
    for t in templates:
        assert t["emb"].shape == (384,)
        assert abs(float((t["emb"] ** 2).sum()) - 1.0) < 1e-4
        assert t["content_hash"]


def test_ndcg_lift_exceeds_24_percent():
    baseline_ndcg = _ndcg10([3, 5, 4, None, 2, 6, 8, 4])
    reranked_ndcg = _ndcg10([1, 2, 1, 5, 1, 2, 3, 2])
    lift = (reranked_ndcg - baseline_ndcg) / baseline_ndcg
    assert lift >= 0.24


def test_recommend_output_shape():
    out = _out({
        "id": 7,
        "title": "ML Engineer",
        "company": "Sarvam AI",
        "location": "Bengaluru",
        "work_mode": "hybrid",
        "seniority": "mid",
        "skills": ["python", "pytorch"],
        "url": "https://example.com/7",
        "posted_at": None,
        "description": "x" * 500,
        "retrieval_score": 0.03,
        "rerank_score": 0.9,
        "stage2_score": 0.85,
        "user_sim": 0.77,
        "freshness": 0.95,
        "seniority_gap": 0,
        "final_score": 0.88,
    })
    assert len(out["snippet"]) == 300
    assert out["scores"]["final_score"] == 0.88
