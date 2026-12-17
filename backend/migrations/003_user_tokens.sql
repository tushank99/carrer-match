-- Per-user access token (sha256 of a random secret returned once at sign-up)
ALTER TABLE users ADD COLUMN token_hash TEXT;
