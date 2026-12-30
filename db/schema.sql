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
    playback_start_seconds NUMERIC(10,3),
    playback_end_seconds NUMERIC(10,3),
    is_published BOOLEAN NOT NULL DEFAULT TRUE,
    analysis_status VARCHAR(20) NOT NULL DEFAULT '',
    analysis_updated_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS phrase_analyses (
    id SERIAL PRIMARY KEY,
    track_id INTEGER NOT NULL REFERENCES tracks(id) ON DELETE CASCADE,
    segment_index INTEGER NOT NULL,
    phrase_hash VARCHAR(64) NOT NULL,
    status VARCHAR(20) NOT NULL,
    result JSONB,
    error TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (track_id, segment_index)
);

CREATE INDEX IF NOT EXISTS ix_phrase_analyses_track_id ON phrase_analyses (track_id);

CREATE TABLE IF NOT EXISTS transcription_jobs (
    id SERIAL PRIMARY KEY,
    job_type VARCHAR(20) NOT NULL DEFAULT '',
    source TEXT NOT NULL DEFAULT '',
    status VARCHAR(20) NOT NULL DEFAULT 'running',
    track_id INTEGER REFERENCES tracks(id) ON DELETE SET NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

INSERT INTO topics (name, slug, is_system)
VALUES ('Main', 'main', TRUE)
ON CONFLICT (slug) DO NOTHING;
