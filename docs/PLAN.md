# CareerMatch — Production Plan (free-tier)

Target: a live, multi-stage job recommender + semantic search + career agent, mapped 1:1 to the
Elip SWE-intern JD (agents, retrieval/ranking/personalisation, semantic search over a changing
index, LLM evaluation, production backend).

## 1. Changes to the original plan (and why)

| Original | Changed to | Reason |
|---|---|---|
| "BM25 via Postgres FTS" | **ParadeDB `pg_search`** (true BM25, Tantivy) inside Postgres 18 alongside pgvector | Postgres `ts_rank` is not BM25; ParadeDB gives real BM25 without a separate search cluster. |
| sentence-transformers + torch | kept: sentence-transformers on **CPU-only PyTorch**, 256-token inputs | CPU wheel keeps the image small; shorter inputs ~2x faster embedding. |
| `vector(384)` | **`halfvec(384)`** + partial HNSW (`WHERE live`) | Halves index RAM; expired/duplicate rows never enter the ANN graph. |
| Cross-encoder over ~300 | Cross-encoder over **top 50–100**, then XGBoost using the CE score as a feature | CPU cross-encoder on 300 pairs ≈ 1–3 s. 100 pairs on MiniLM ONNX ≈ 100–200 ms. |
| Train XGBoost on 200 hand labels | Train on **synthetic queries + hard negatives** (and later click logs); **evaluate** on the 200 hand labels | 200 labels can't train a ranker; they're the honest test set. |
| Kaggle dump for scale in prod | Kaggle rows stored with `source='kaggle'`, **hidden from users by default**, used for scale/churn tests and eval | 2023–24 postings are stale; showing them to real users is a bug. |
| Mostly US ATS boards | Indian companies on Greenhouse/Lever/Ashby (Razorpay, Groww, Meesho, CRED, Paytm, Zeta, Sarvam…) | Adzuna dropped: its free tier is 25 test calls. ATS board APIs are free and keyless. |
| Real users on day 10 | **Soft-launch an MVP at end of week 1** (search + resume match) | "Live, actively used" needs usage *time*; feedback also feeds personalisation. |
| 10 days | **~3 weeks realistic** (MVP in 1) | Eval + agent + deploy each take longer than planned. |

## 2. Free-tier stack

| Concern | Choice | Free limits / cost |
|---|---|---|
| API | FastAPI (async), psycopg 3 pool | — |
| DB + vectors + FTS | Postgres 17 + pgvector 0.8 (`pgvector/pgvector:pg17`) | self-hosted |
| Cache + queue | Redis 7 + **arq** worker (async, lighter than Celery) | self-hosted |
| Embeddings | `BAAI/bge-small-en-v1.5` via sentence-transformers (PyTorch CPU) | $0 |
| Reranker | `cross-encoder/ms-marco-TinyBERT-L-2-v2` (fast) or `MiniLM-L-6-v2` via sentence-transformers | $0 |
| Learning-to-rank | XGBoost LambdaMART | $0 |
| LLM | **Groq** (`openai/gpt-oss-120b` for explanations/agent, `gpt-oss-20b` for cheap tasks), **Gemini API** free tier as fallback — both via OpenAI-compatible client | Groq free ~30 RPM / daily caps → cache explanations in Postgres |
| Job data | Greenhouse / Lever / Ashby public board APIs (84 boards, ~13.4K postings) | free, no key |
| LLM tracing | Langfuse Cloud (hobby) | free tier |
| Eval | RAGAS + LLM-as-judge (Groq) + promptfoo | OSS |
| Errors | Sentry | free tier |
| Metrics/traces | OpenTelemetry → Grafana Cloud | free tier |
| Frontend | React (Vite) + Tailwind on Vercel / Cloudflare Pages | free |
| Auth | Supabase Auth (Google sign-in), JWT verified in FastAPI | free 50K MAU |
| Hosting | **Oracle Cloud Always Free** A1 VM (4 OCPU / 24 GB, forever) for API + DB + worker; frontend on Render/Vercel static (free) | $0 |
| TLS / proxy | Caddy (auto HTTPS) | free |
| CI/CD | GitHub Actions (public repo) → build image → GHCR → SSH deploy | free |

Capacity estimate: 250K live jobs × 384 dims × 2 bytes ≈ 190 MB vectors + HNSW ≈ 400–600 MB.
That fits comfortably on a 4 GB box alongside Postgres FTS and the API.

## 3. Architecture

```
            ┌─────────── arq worker (cron) ────────────┐
ATS APIs ──▶│ fetch → normalize → hash → upsert → expire│──▶ Postgres (jobs, halfvec, tsvector)
Adzuna   ──▶│ dedupe → embed changed rows only          │        ▲
Kaggle   ──▶└───────────────────────────────────────────┘        │
                                                                  │
React UI ──▶ FastAPI ──▶ 1 Retrieval: lexical ∥ dense (HNSW, iterative scan) + filters → RRF  (~300)
                       ─▶ 2 Ranking: cross-encoder top-100 → XGBoost (features)          (~50)
                       ─▶ 3 Personalise: user vector, MMR, freshness decay, seen-filter   (10)
                       ─▶ 4 LLM: Pydantic "why it fits / skill gaps", agent w/ tools+memory
                       Redis: query-embedding + result cache, rate limits
```

## 4. Phases

**Phase 1 — Index + hybrid retrieval (days 1–3)** ✅ done
- Schema + migrations; Greenhouse/Lever/Ashby/Adzuna/Kaggle ingestors
- Normalisation: HTML→text, work mode, seniority, country, skills taxonomy
- Content-hash change detection, per-board snapshot expiry with mass-expiry guard, TTL expiry for feeds
- Exact-hash dedupe (`dup_of`), incremental embedding (`embedded_hash != content_hash`)
- `/v1/search` with `mode=lexical|dense|hybrid`, RRF, filters, per-stage timings; `/v1/stats` freshness metrics

**Phase 2 — Eval harness first (days 4–5).** Build it before the ranker so every later stage is measured.
- Synthetic queries: Groq writes 1–3 queries per sampled posting → (query, relevant_id)
- Hand-label ~200 resume→job pairs (graded 0–3) with a small labelling UI/CLI
- Metrics: recall@{10,100,300}, MRR, NDCG@10; P50/P95 per stage
- Ablation table: lexical vs dense vs hybrid → (later) +rerank, +LTR, +personalisation
- GitHub Actions gate on a frozen fixture DB snapshot

**Phase 3 — Ranking (days 6–7)**
- Cross-encoder rerank top-100
- Features: CE score, dense sim, lexical rank, skill Jaccard, title sim, seniority gap, recency, location match
- XGBoost LambdaMART trained on synthetic + hard negatives; report NDCG@10 on hand labels

**Phase 4 — Users + personalisation + MVP launch (days 8–10)**
- Supabase auth, resume upload (PDF → text → Groq structured profile)
- Interaction log (impression/click/save/apply/dismiss)
- User vector = resume emb blended with EMA of positive interactions; MMR; freshness decay; seen-filter
- React UI, deploy, **soft launch** to college/WhatsApp/LinkedIn groups

**Phase 5 — LLM layer (days 11–13)**
- Pydantic-validated `MatchExplanation {fit_summary, matched_skills, missing_skills, seniority_fit, confidence}`
  with retry-on-validation-error; cached by (user_profile_hash, job_content_hash)
- Agent with tool calling: `search_jobs`, `get_profile`, `save_job`, `explain_match`, `skill_gap_plan`;
  conversation memory (last N turns + rolling summary + persisted user facts)
- RAGAS faithfulness/answer-relevancy + judge rubric, in the CI gate

**Phase 6 — Scale + ops (days 14–16)**
- Churn simulator (replays add/update/expire at N/hr against the Kaggle corpus) while load-testing with Locust
- Report: P95 latency under write load, upsert throughput, freshness lag, stale-result rate
- OTel traces, Sentry, Langfuse; README with ablation + latency tables; demo video

## 5. What to measure (for CV numbers)
- Live index size, jobs updated/hour, freshness lag (P95)
- recall@100, NDCG@10 per ablation row
- P50/P95 latency per stage, under churn
- Faithfulness / judge score of explanations
- Real users: sign-ups, weekly actives, saves/applies
