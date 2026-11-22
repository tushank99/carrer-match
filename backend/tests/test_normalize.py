from app.ingest.normalize import (JobRecord, finalize, html_to_text, infer_country, infer_seniority,
                                  infer_work_mode)
from app.ingest.skills import extract_skills
from app.retrieval import Hit, rrf_fuse


def test_seniority():
    assert infer_seniority("Software Engineering Intern (Summer 2026)") == "intern"
    assert infer_seniority("Senior Backend Engineer") == "senior"
    assert infer_seniority("Staff Engineer, Search") == "lead"
    assert infer_seniority("Software Engineer I") == "entry"
    assert infer_seniority("SDE II") == "mid"
    assert infer_seniority("Backend Engineer") == "unknown"


def test_work_mode_and_country():
    assert infer_work_mode("Remote - India", "SWE") == "remote"
    assert infer_work_mode("Bengaluru", "SWE", "Hybrid") == "hybrid"
    assert infer_work_mode(None, "SWE") == "unknown"
    assert infer_country("Bangalore, Karnataka") == "IN"
    assert infer_country("San Francisco, CA") == "US"
    assert infer_country("Austin, TX") == "US"
    assert infer_country("Mars") is None


def test_html_to_text_escaped_greenhouse():
    raw = "&lt;p&gt;Build &amp;amp; ship&lt;/p&gt;&lt;ul&gt;&lt;li&gt;Python&lt;/li&gt;&lt;/ul&gt;"
    text = html_to_text(raw, escaped=True)
    assert "<" not in text and "Build & ship" in text and "Python" in text


def test_skills_no_false_positives():
    s = extract_skills("We use Python, FastAPI, Postgres and Docker on AWS. Experience with RAG and LLMs.")
    assert {"python", "fastapi", "postgresql", "docker", "aws", "rag", "llm"} <= set(s)
    assert "go" not in extract_skills("you will go above and beyond")
    assert "go" in extract_skills("Backend in Go and Kotlin")
    assert "r" not in extract_skills("R&D team in our region")


def _rec(**kw):
    base = dict(source="greenhouse", source_job_id="1", company="Acme", company_slug="acme",
                title="Backend Engineer", location="Bengaluru", description="Python services")
    return finalize(JobRecord(**{**base, **kw}))


def test_content_hash_stable_and_sensitive():
    a, b = _rec(), _rec(source_job_id="2")  # repost with a new id → same hash (dedupe)
    assert a.content_hash == b.content_hash
    assert _rec(description="Python  services ").content_hash == a.content_hash  # whitespace-insensitive
    assert _rec(description="Go services").content_hash != a.content_hash
    assert a.country == "IN" and a.work_mode == "onsite"


def test_rrf():
    fused = rrf_fuse({"lexical": [(1, 9.0), (2, 8.0)], "dense": [(2, 0.9), (3, 0.8)]}, k=60)
    assert [h.id for h in fused] == [2, 1, 3]  # doc in both lists wins
    top: Hit = fused[0]
    assert top.lexical_rank == 2 and top.dense_rank == 1
