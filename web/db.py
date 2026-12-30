from __future__ import annotations
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from sqlalchemy import Boolean, DateTime, ForeignKey, Integer, LargeBinary, Numeric, String, Text, UniqueConstraint, create_engine, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship, sessionmaker
DEFAULT_DB_URL = os.getenv("DATABASE_URL", "postgresql+psycopg://postgres:postgres@db:5432/transcriber")
RUNTIME_CONFIG = Path(os.getenv("DB_RUNTIME_CONFIG", "/app/runtime/database.json"))


def _configured_url() -> str:
    try:
        data = json.loads(RUNTIME_CONFIG.read_text(encoding="utf-8"))
        url = str(data.get("url", "")).strip()
        if url:
            return url
    except (OSError, json.JSONDecodeError, TypeError):
        pass
    return DEFAULT_DB_URL


DB_URL = _configured_url()
engine = create_engine(DB_URL, pool_pre_ping=True)
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)


def database_url() -> str:
    return DB_URL


def default_database_url() -> str:
    return DEFAULT_DB_URL


def runtime_settings() -> dict:
    try:
        data = json.loads(RUNTIME_CONFIG.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def save_runtime_settings(settings: dict) -> None:
    RUNTIME_CONFIG.parent.mkdir(parents=True, exist_ok=True)
    RUNTIME_CONFIG.write_text(json.dumps(settings), encoding="utf-8")
    try:
        RUNTIME_CONFIG.chmod(0o600)
    except OSError:
        pass


def configure_database(url: str) -> None:
    global DB_URL, engine, SessionLocal
    new_engine = create_engine(url, pool_pre_ping=True)
    with new_engine.connect() as connection:
        connection.execute(text("SELECT 1"))
    old_engine = engine
    engine = new_engine
    SessionLocal.configure(bind=engine)
    DB_URL = url
    old_engine.dispose()
    settings = runtime_settings()
    settings["url"] = url
    save_runtime_settings(settings)
class Base(DeclarativeBase): pass
class Topic(Base):
    __tablename__ = "topics"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(200), unique=True)
    slug: Mapped[str] = mapped_column(String(220), unique=True)
    is_system: Mapped[bool] = mapped_column(Boolean, default=False)
    banner_data: Mapped[bytes | None] = mapped_column(LargeBinary)
    banner_mime: Mapped[str | None] = mapped_column(String(100))
    tracks: Mapped[list["Track"]] = relationship(back_populates="topic")
class Track(Base):
    __tablename__ = "tracks"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    topic_id: Mapped[int] = mapped_column(ForeignKey("topics.id", ondelete="RESTRICT"))
    title: Mapped[str] = mapped_column(String(300))
    slug: Mapped[str] = mapped_column(String(320), unique=True)
    source_url: Mapped[str | None] = mapped_column(Text)
    description: Mapped[str] = mapped_column(Text, default="")
    language: Mapped[str | None] = mapped_column(String(20))
    transcript: Mapped[str] = mapped_column(Text, default="")
    transcript_json: Mapped[dict | None] = mapped_column(JSONB)
    audio_data: Mapped[bytes | None] = mapped_column(LargeBinary)
    audio_mime: Mapped[str] = mapped_column(String(100), default="audio/mpeg")
    duration_seconds: Mapped[float | None] = mapped_column(Numeric(10, 3))
    playback_start_seconds: Mapped[float | None] = mapped_column(Numeric(10, 3))
    playback_end_seconds: Mapped[float | None] = mapped_column(Numeric(10, 3))
    is_published: Mapped[bool] = mapped_column(Boolean, default=True)
    analysis_status: Mapped[str] = mapped_column(String(20), default="")
    analysis_updated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    topic: Mapped[Topic] = relationship(back_populates="tracks")


class TranscriptionJob(Base):
    __tablename__ = "transcription_jobs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    job_type: Mapped[str] = mapped_column(String(20), default="")
    source: Mapped[str] = mapped_column(Text, default="")
    status: Mapped[str] = mapped_column(String(20), default="running")
    track_id: Mapped[int | None] = mapped_column(ForeignKey("tracks.id", ondelete="SET NULL"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), onupdate=lambda: datetime.now(timezone.utc))


class PhraseAnalysis(Base):
    __tablename__ = "phrase_analyses"
    __table_args__ = (UniqueConstraint("track_id", "segment_index", name="uq_phrase_analyses_track_segment"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    track_id: Mapped[int] = mapped_column(ForeignKey("tracks.id", ondelete="CASCADE"))
    segment_index: Mapped[int] = mapped_column(Integer)
    phrase_hash: Mapped[str] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(20))
    result: Mapped[dict | None] = mapped_column(JSONB)
    error: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), onupdate=lambda: datetime.now(timezone.utc))


def init_db() -> None:
    Base.metadata.create_all(engine)
    with engine.begin() as conn:
        conn.execute(text("ALTER TABLE topics ADD COLUMN IF NOT EXISTS banner_data BYTEA"))
        conn.execute(text("ALTER TABLE topics ADD COLUMN IF NOT EXISTS banner_mime VARCHAR(100)"))
        conn.execute(text("ALTER TABLE tracks ADD COLUMN IF NOT EXISTS analysis_status VARCHAR(20) NOT NULL DEFAULT ''"))
        conn.execute(text("ALTER TABLE tracks ADD COLUMN IF NOT EXISTS analysis_updated_at TIMESTAMPTZ"))
        conn.execute(text("ALTER TABLE tracks ADD COLUMN IF NOT EXISTS playback_start_seconds NUMERIC(10,3)"))
        conn.execute(text("ALTER TABLE tracks ADD COLUMN IF NOT EXISTS playback_end_seconds NUMERIC(10,3)"))
        conn.execute(text("INSERT INTO topics (name, slug, is_system) VALUES ('Main', 'main', TRUE) ON CONFLICT (slug) DO NOTHING"))
