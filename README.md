# CareerMatch — Multi-Stage Job Recommender, Semantic Search & Career Agent

Upload a resume → get jobs ranked for you with "why this fits + skill gaps", search a live jobs index,
or ask a tool-using career agent. Full roadmap: [docs/PLAN.md](docs/PLAN.md).

```
Greenhouse/Lever/Ashby ─▶ ingest worker: normalize → content-hash upsert → expire → dedupe → embed changed only
                                                   │
                                     Postgres 18 (ParadeDB BM25 + pgvector HNSW)
                                                   │
1 Retrieval   BM25 ∥ dense (bge-small, PyTorch) + filters → RRF            ~300
2 Ranking     cross-encoder (sentence-transformers) → XGBoost LambdaMART     ~30
3 Personalise resume ⊕ saved/clicked jobs vector, seniority fit,
              freshness decay, MMR diversity, hide dismissed/applied         10
4 LLM         Groq (gpt-oss-120b) → Gemini fallback; Pydantic-validated explanations;
              agent with tools (search_jobs, save_job, explain_match, ...) + conversation memory
```

## Stack (all free)
FastAPI · Postgres 18 + ParadeDB pg_search (BM25) + pgvector · Redis · arq · sentence-transformers (PyTorch CPU) ·
XGBoost · Groq / Gemini free tiers · React (Vite) · Docker Compose · Caddy · GitHub Actions

## Run
```bash
cp .env.example .env                      # add GROQ_API_KEY (and GEMINI_API_KEY for fallback)
docker compose up -d db redis
docker compose run --rm api python -m app.cli migrate
docker compose run --rm api python -m app.cli ingest     # boards in data/companies.yaml
docker compose run --rm api python -m app.cli embed      # only new/changed postings
docker compose up -d api worker                          # API :8000; worker re-ingests every 6h
cd frontend && npm install && npm run dev                # UI :5173
```

Evaluation & load:
```bash
R="docker compose run --rm api python -m app.cli"
$R eval-gen --n 100                                    # test set: LLM writes a query per sampled job
$R eval-gen --n 300 --name train.jsonl --skip synthetic.jsonl   # disjoint train set
$R train-ltr                                           # XGBoost LambdaMART → data/models/ltr.json
$R eval                                                # ablation → data/eval/results.md
$R churn --duration 120 --events-per-hour 3600         # latency under index writes → data/eval/churn.json
$R judge --n 8                                         # LLM-as-judge + grounding → data/eval/llm_judge.json
```
CI ([.github/workflows/ci.yml](.github/workflows/ci.yml)) ingests the starter boards and fails the build if
NDCG@10 or judge faithfulness drop below their gates. Deploy: [deploy/README.md](deploy/README.md).

## API
User-scoped routes need `Authorization: Bearer <token>` (returned once by `POST /v1/users`). All routes are
rate-limited per IP, and LLM-backed routes share a daily budget ([deploy/README.md](deploy/README.md#protection-built-in)).

| Endpoint | Purpose |
|---|---|
| `POST /v1/search` | hybrid search (`mode`: lexical / dense / hybrid, `rerank`, filters, `debug`) |
| `POST /v1/users`, `/v1/users/upload` | resume (text / PDF) → structured profile + embedding |
| `POST /v1/users/{id}/recommendations` | full 3-stage pipeline with per-stage timings + Redis caching |
| `GET /v1/users/{id}/saved`, `DELETE /v1/users/{id}/saved/{job}` | list / unsave user's saved jobs |
| `GET /v1/users/{id}/jobs/{job}/explain` | LLM fit explanation (cached per profile + job content) |
| `POST /v1/interactions` | click / save / apply / dismiss → feeds personalisation |
| `POST /v1/agent/chat` | tool-using career agent with session memory |
| `GET /v1/stats` | index size, duplicates, embed backlog, freshness lag |

## Layout
```
backend/app/
  ingest/        sources (ATS APIs) · normalize · skills taxonomy · pipeline (upsert/expire/dedupe/embed)
  retrieval.py   BM25 ∥ dense → RRF        rerank.py     cross-encoder
  recommend.py   personalisation + MMR     profiles.py   resume → profile, match explanations
  llm.py         Groq/Gemini + structured   agent.py      tool-calling agent + memory
  evaluation.py  synthetic queries, recall/MRR/NDCG ablation      ltr.py  XGBoost LambdaMART features/train
  churn.py       write-load simulator                             judge.py LLM-as-judge for explanations
  main.py · api_v1.py · worker.py · cli.py
frontend/        React + TypeScript UI (onboard, For you, Search, Saved jobs, AI Chat Panel)
deploy/          prod compose + Caddy (HTTPS) for a free VM
data/            companies.yaml (84 boards) · companies.small.yaml (10 starter boards, used in CI) · eval/ reports
```
