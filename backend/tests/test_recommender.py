from datetime import UTC, datetime, timedelta

import numpy as np

from app.ltr import FEATURES, features
from app.recommend import freshness, mmr, profile_query, seniority_gap
from app.retrieval import Filters, build_where, rrf_fuse


def test_build_where_filters():
    where, params = build_where(Filters(
        location="Bengaluru",
        country="in",
        work_mode=["remote", "hybrid"],
        seniority=["intern", "entry"],
        posted_within_days=14,
        companies=["razorpay"],
        skills_any=["Python", "FastAPI"],
        exclude_ids=[10, 20],
    ))
    assert "j.expired_at IS NULL AND j.dup_of IS NULL" in where
    assert "j.source <> 'kaggle'" in where
    assert params["loc"] == "%Bengaluru%"
    assert params["country"] == "IN"
    assert params["skills"] == ["python", "fastapi"]
    assert params["excl"] == [10, 20]

    where_arch, _ = build_where(Filters(include_archive=True))
    assert "kaggle" not in where_arch


def test_ltr_features_shape_and_desc_len():
    cand = {
        "title": "Senior Python Backend Engineer",
        "location": "Bengaluru, India",
        "seniority": "senior",
        "skills": ["python", "fastapi", "postgresql"],
        "description": "short",
        "desc_len": 2500,
        "posted_at": datetime.now(UTC) - timedelta(days=3),
        "rerank_score": 0.91,
        "retrieval_score": 0.032,
        "lexical_score": 8.5,
        "lexical_rank": 2,
        "dense_score": 0.87,
        "dense_rank": 1,
    }
    vec = features("senior python fastapi engineer bengaluru", cand)
    assert len(vec) == len(FEATURES)
    assert vec[0] == 0.91
    assert vec[7] >= 2.0  # skill_overlap: python, fastapi
    assert vec[9] == 1.0  # loc_match: bengaluru
    assert vec[10] == 1.0  # seniority_match: senior
    assert abs(vec[12] - np.log1p(2500)) < 1e-5


def test_seniority_gap_and_freshness():
    assert seniority_gap("intern", "intern") == 0
    assert seniority_gap("intern", "entry") == 0
    assert seniority_gap("intern", "senior") == 2
    assert seniority_gap("entry", "senior") == 2
    assert seniority_gap("unknown", "lead") == 0

    now = datetime.now(UTC)
    assert freshness(now) > 0.99
    assert abs(freshness(now - timedelta(days=21)) - 0.5) < 0.02


def test_mmr_promotes_diversity():
    v1 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    v2 = np.array([0.99, 0.14, 0.0], dtype=np.float32)
    v2 /= np.linalg.norm(v2)
    v3 = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    cands = [
        {"id": 1, "final_score": 0.90, "emb": v1},
        {"id": 2, "final_score": 0.88, "emb": v2},
        {"id": 3, "final_score": 0.82, "emb": v3},
    ]
    picked = mmr(cands, k=2, lam=0.75)
    assert [c["id"] for c in picked] == [1, 3]


def test_profile_query_and_rrf_tiebreak():
    q = profile_query({
        "headline": "Backend & ML Engineer",
        "target_roles": ["Backend Engineer", "ML Engineer"],
        "skills": ["python", "fastapi", "pytorch"],
    })
    assert "Backend Engineer" in q and "python" in q
    fused = rrf_fuse({"lexical": [(10, 5.0), (11, 4.0)], "dense": [(11, 0.9), (12, 0.7)]}, k=60)
    assert fused[0].id == 11
