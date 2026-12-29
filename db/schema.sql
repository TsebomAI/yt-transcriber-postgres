-- Canonical schema for the content site. The application creates it automatically.
CREATE TABLE IF NOT EXISTS topics (
    id SERIAL PRIMARY KEY,
    name VARCHAR(200) NOT NULL UNIQUE,
    slug VARCHAR(220) NOT NULL UNIQUE,
    is_system BOOLEAN NOT NULL DEFAULT FALSE,
    banner_data BYTEA,
    banner_mime VARCHAR(100),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS tracks (
    id SERIAL PRIMARY KEY,
    topic_id INTEGER NOT NULL REFERENCES topics(id) ON DELETE RESTRICT,
    title VARCHAR(300) NOT NULL,
    slug VARCHAR(320) NOT NULL UNIQUE,
    source_url TEXT,
    description TEXT NOT NULL DEFAULT '',
    language VARCHAR(20),
    transcript TEXT NOT NULL DEFAULT '',
    transcript_json JSONB,
    audio_data BYTEA,
    audio_mime VARCHAR(100) NOT NULL DEFAULT 'audio/mpeg',
    duration_seconds NUMERIC(10,3),
    is_published BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

INSERT INTO topics (name, slug, is_system)
VALUES ('Main', 'main', TRUE)
ON CONFLICT (slug) DO NOTHING;
