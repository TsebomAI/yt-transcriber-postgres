from __future__ import annotations
import os
from sqlalchemy import Boolean, ForeignKey, Integer, LargeBinary, Numeric, String, Text, create_engine, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship, sessionmaker
DB_URL = os.getenv("DATABASE_URL", "postgresql+psycopg://postgres:postgres@db:5432/transcriber")
engine = create_engine(DB_URL, pool_pre_ping=True)
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)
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
    is_published: Mapped[bool] = mapped_column(Boolean, default=True)
    topic: Mapped[Topic] = relationship(back_populates="tracks")
def init_db() -> None:
    Base.metadata.create_all(engine)
    with engine.begin() as conn:
        conn.execute(text("ALTER TABLE topics ADD COLUMN IF NOT EXISTS banner_data BYTEA"))
        conn.execute(text("ALTER TABLE topics ADD COLUMN IF NOT EXISTS banner_mime VARCHAR(100)"))
        conn.execute(text("INSERT INTO topics (name, slug, is_system) VALUES ('Main', 'main', TRUE) ON CONFLICT (slug) DO NOTHING"))
