CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;

CREATE TABLE jobs (
    id              BIGSERIAL PRIMARY KEY,
    source          TEXT        NOT NULL,
    source_job_id   TEXT        NOT NULL,
    company         TEXT        NOT NULL,
    company_slug    TEXT        NOT NULL,
    title           TEXT        NOT NULL,
    location        TEXT,
    country         TEXT,
    work_mode       TEXT        NOT NULL DEFAULT 'unknown',
    seniority       TEXT        NOT NULL DEFAULT 'unknown',
    employment_type TEXT,
    department      TEXT,
    description     TEXT        NOT NULL,
    skills          TEXT[]      NOT NULL DEFAULT '{}',
    url             TEXT,
    salary_min      NUMERIC,
    salary_max      NUMERIC,
    salary_currency TEXT,
    posted_at       TIMESTAMPTZ,
    first_seen_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_seen_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    expired_at      TIMESTAMPTZ,                         -- soft delete
    dup_of          BIGINT REFERENCES jobs(id) ON DELETE SET NULL,
    content_hash    TEXT        NOT NULL,
    embedding       halfvec(384),
    embedded_hash   TEXT,                                -- content_hash the embedding was computed from
    embedded_at     TIMESTAMPTZ,
    CONSTRAINT jobs_source_uk UNIQUE (source, source_job_id),
    CONSTRAINT jobs_work_mode_ck CHECK (work_mode IN ('remote', 'hybrid', 'onsite', 'unknown')),
    CONSTRAINT jobs_seniority_ck CHECK (seniority IN ('intern', 'entry', 'mid', 'senior', 'lead', 'unknown'))
);

-- Lexical: true BM25 when ParadeDB pg_search is allowed (local/VM); Neon deprecates pg_search and uses Postgres FTS GIN (004_fts_tsvector.sql).
DO $$
BEGIN
    CREATE EXTENSION IF NOT EXISTS pg_search;
    CREATE INDEX jobs_bm25 ON jobs USING bm25 (
        id,
        (title::pdb.simple('stemmer=english')),
        company,
        (description::pdb.simple('stemmer=english')),
        work_mode, seniority, country, source, company_slug, expired_at, dup_of
    );
EXCEPTION WHEN OTHERS THEN
    RAISE NOTICE 'Skipping ParadeDB pg_search/BM25 index (%): %', SQLSTATE, SQLERRM;
END $$;
-- Dense: only live, canonical rows enter the ANN graph
CREATE INDEX jobs_embedding_hnsw ON jobs USING hnsw (embedding halfvec_cosine_ops)
    WITH (m = 16, ef_construction = 64)
    WHERE expired_at IS NULL AND dup_of IS NULL;
-- Filters
CREATE INDEX jobs_live_posted ON jobs (posted_at DESC) WHERE expired_at IS NULL AND dup_of IS NULL;
CREATE INDEX jobs_location_trgm ON jobs USING gin (location gin_trgm_ops);
CREATE INDEX jobs_skills_gin ON jobs USING gin (skills);
-- Maintenance
CREATE INDEX jobs_board ON jobs (source, company_slug, last_seen_at) WHERE expired_at IS NULL;
CREATE INDEX jobs_content_hash ON jobs (content_hash) WHERE expired_at IS NULL;
CREATE INDEX jobs_pending_embed ON jobs (id)
    WHERE expired_at IS NULL AND embedded_hash IS DISTINCT FROM content_hash;

CREATE TABLE ingest_runs (
    id            BIGSERIAL PRIMARY KEY,
    source        TEXT        NOT NULL,
    started_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    finished_at   TIMESTAMPTZ,
    boards_ok     INT NOT NULL DEFAULT 0,
    boards_failed INT NOT NULL DEFAULT 0,
    jobs_seen     INT NOT NULL DEFAULT 0,
    jobs_new      INT NOT NULL DEFAULT 0,
    jobs_updated  INT NOT NULL DEFAULT 0,
    jobs_expired  INT NOT NULL DEFAULT 0,
    errors        JSONB NOT NULL DEFAULT '[]'
);
CREATE INDEX ingest_runs_started ON ingest_runs (source, started_at DESC);
