CREATE TABLE users (
    id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    name        TEXT,
    resume_text TEXT        NOT NULL,
    profile     JSONB       NOT NULL DEFAULT '{}',
    embedding   halfvec(384),
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE interactions (
    id         BIGSERIAL PRIMARY KEY,
    user_id    UUID   NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    job_id     BIGINT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    kind       TEXT   NOT NULL CHECK (kind IN ('impression', 'click', 'save', 'apply', 'dismiss')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX interactions_user ON interactions (user_id, created_at DESC);

-- Cached LLM explanations; valid while both profile and job content are unchanged
CREATE TABLE explanations (
    user_id      UUID   NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    job_id       BIGINT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    profile_hash TEXT   NOT NULL,
    job_hash     TEXT   NOT NULL,
    payload      JSONB  NOT NULL,
    model        TEXT,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (user_id, job_id)
);

-- Agent conversation memory
CREATE TABLE chat_messages (
    id         BIGSERIAL PRIMARY KEY,
    session_id TEXT NOT NULL,
    user_id    UUID REFERENCES users(id) ON DELETE CASCADE,
    role       TEXT NOT NULL,
    content    TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX chat_messages_session ON chat_messages (session_id, id);
