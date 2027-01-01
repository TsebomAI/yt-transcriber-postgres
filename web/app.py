from __future__ import annotations
import json
import logging
import re
import tempfile
from datetime import datetime, timedelta, timezone
import os
import subprocess
import threading
import time
from pathlib import Path
from urllib.parse import quote, unquote
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from sqlalchemy import func, select, text
from sqlalchemy.orm import selectinload
from .db import (
    PhraseAnalysis,
    SessionLocal,
    Topic,
    Track,
    TranscriptionJob,
    configure_database,
    database_url,
    default_database_url,
    init_db,
    runtime_settings,
    save_runtime_settings,
)
from .llm import analyze_phrase, correct_transcript_phrase, is_analysis_enabled, phrase_hash

logger = logging.getLogger(__name__)
app = FastAPI(title="YT Transcriber Content")
app.mount("/static", StaticFiles(directory="web/static"), name="static")
templates = Jinja2Templates(directory="web/templates")

def _static_version() -> str:
    try:
        return str(int(Path("web/static/style.css").stat().st_mtime))
    except OSError:
        return "1"

templates.env.globals["STATIC_VERSION"] = _static_version()
_backup_thread: threading.Thread | None = None
_backup_stop = threading.Event()


def _create_scheduled_backup() -> None:
    backup_dir = Path(os.getenv("DB_BACKUP_DIR", "/app/runtime/backups"))
    backup_dir.mkdir(parents=True, exist_ok=True)
    filename = f"database-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}.dump"
    env = os.environ.copy()
    env["PGPASSWORD"] = _database_password(database_url())
    result = subprocess.run(
        ["pg_dump", "--format=custom", "--no-owner", "--no-privileges", "--file", str(backup_dir / filename), _pg_dump_url(database_url())],
        env=env, capture_output=True, text=True, timeout=3600, check=False,
    )
    if result.returncode:
        logger.error("Scheduled pg_dump failed: %s", result.stderr)


def _database_change_marker() -> str:
    with SessionLocal() as db:
        return str(db.execute(text("SELECT pg_current_wal_lsn()")).scalar_one())


def _backup_worker() -> None:
    while not _backup_stop.wait(30):
        settings = runtime_settings()
        if not settings.get("backup_enabled"):
            continue
        now = datetime.now().astimezone()
        if now.hour != 0 or now.minute != 0:
            continue
        today = now.date().isoformat()
        if settings.get("last_backup_date") == today:
            continue
        try:
            current_marker = _database_change_marker()
            if settings.get("last_backup_marker") == current_marker:
                settings["last_backup_date"] = today
                save_runtime_settings(settings)
                continue
            _create_scheduled_backup()
            settings["last_backup_marker"] = current_marker
            settings["last_backup_date"] = today
            settings["last_backup_at"] = time.time()
            save_runtime_settings(settings)
        except Exception:
            logger.exception("Scheduled database backup failed")


def _start_backup_worker() -> None:
    global _backup_thread
    if _backup_thread and _backup_thread.is_alive():
        return
    _backup_stop.clear()
    _backup_thread = threading.Thread(target=_backup_worker, name="database-backup", daemon=True)
    _backup_thread.start()
def slugify(value: str) -> str:
    value = re.sub(r"[^\w\s-]", "", value.lower(), flags=re.UNICODE).strip()
    return re.sub(r"[-\s]+", "-", value) or "item"
@app.on_event("startup")
def startup():
    init_db()
    # Jobs from a previous process run can never finish; mark them failed so
    # the admin buttons do not stay in the "transcribing" state forever.
    _start_backup_worker()
    with SessionLocal() as db:
        stale = db.scalars(
            select(TranscriptionJob).where(TranscriptionJob.status == "running")
        ).all()
        for job in stale:
            job.status = "failed"
            job.updated_at = _utc_now()
        if stale:
            db.commit()
@app.get("/", response_class=HTMLResponse)
def home():
    return RedirectResponse("/admin", 307)
@app.get("/topic/{slug}/banner")
def topic_banner(slug: str):
    with SessionLocal() as db:
        topic = db.scalar(select(Topic).where(Topic.slug == slug))
        if topic is None or topic.banner_data is None or topic.banner_mime is None:
            raise HTTPException(404, "Баннер темы не найден")
        banner_data, banner_mime = topic.banner_data, topic.banner_mime
    # A new upload replaces these BYTEA values in the same topic row.
    # Disable browser caching so the new banner is shown immediately.
    return Response(
        banner_data,
        media_type=banner_mime,
        headers={"Cache-Control": "no-cache, must-revalidate"},
    )

@app.post("/topic/{slug}/name")
def update_topic_name(slug: str, name: str = Form(...)):
    name = name.strip()
    if not name:
        raise HTTPException(400, "Название темы не может быть пустым")
    if len(name) > 200:
        raise HTTPException(400, "Название темы не должно превышать 200 символов")
    with SessionLocal() as db:
        topic = db.scalar(select(Topic).where(Topic.slug == slug))
        if topic is None:
            raise HTTPException(404, "Тема не найдена")
        if topic.is_system:
            raise HTTPException(403, "Название системной темы нельзя изменить")
        duplicate = db.scalar(select(Topic.id).where(Topic.name == name, Topic.id != topic.id))
        if duplicate is not None:
            raise HTTPException(409, "Тема с таким названием уже существует")
        topic.name = name
        db.commit()
    return RedirectResponse(f"/topic/{slug}", 303)

@app.post("/topic/{slug}/banner")
async def upload_topic_banner(slug: str, banner: UploadFile = File(...)):
    allowed_types = {"image/jpeg", "image/png", "image/webp", "image/gif"}
    if banner.content_type not in allowed_types:
        raise HTTPException(400, "Поддерживаются изображения JPEG, PNG, WebP и GIF")
    data = await banner.read(8 * 1024 * 1024 + 1)
    if not data or len(data) > 8 * 1024 * 1024:
        raise HTTPException(400, "Размер баннера должен быть от 1 байта до 8 МБ")
    signatures = {
        "image/jpeg": data.startswith(b"\xff\xd8\xff"),
        "image/png": data.startswith(b"\x89PNG\r\n\x1a\n"),
        "image/webp": len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP",
        "image/gif": data.startswith((b"GIF87a", b"GIF89a")),
    }
    if not signatures[banner.content_type]:
        raise HTTPException(400, "Тип файла не совпадает с содержимым изображения")
    with SessionLocal() as db:
        topic = db.scalar(select(Topic).where(Topic.slug == slug))
        if topic is None:
            raise HTTPException(404, "Тема не найдена")
        topic.banner_data = data
        topic.banner_mime = banner.content_type
        db.commit()
    return RedirectResponse(f"/topic/{slug}", 303)

@app.post("/topic/{slug}/banner/delete")
def delete_topic_banner(slug: str):
    with SessionLocal() as db:
        topic = db.scalar(select(Topic).where(Topic.slug == slug))
        if topic is None:
            raise HTTPException(404, "Тема не найдена")
        topic.banner_data = None
        topic.banner_mime = None
        db.commit()
    return RedirectResponse(f"/topic/{slug}", 303)

@app.get("/topic/{slug}", response_class=HTMLResponse)
def topic_page(request: Request, slug: str):
    with SessionLocal() as db:
        topic = db.scalar(
            select(Topic).options(selectinload(Topic.tracks)).where(Topic.slug == slug)
        )
        tracks = list(topic.tracks) if topic else []
        topic_has_banner = bool(topic and topic.banner_data)
        all_topics = db.scalars(select(Topic).order_by(Topic.name)).all()
        topic_options = [{"id": item.id, "name": item.name} for item in all_topics]
        topic_is_system = bool(topic and topic.is_system)
    if not topic: raise HTTPException(404)
    return templates.TemplateResponse(request=request, name="topic.html", context={"topic": topic, "tracks": tracks, "topics": topic_options, "topic_has_banner": topic_has_banner, "topic_is_system": topic_is_system})
@app.post("/topic/{slug}/tracks/{track_id}/move")
def move_track(slug: str, track_id: int, topic_id: int = Form(...)):
    with SessionLocal() as db:
        current_topic = db.scalar(select(Topic).where(Topic.slug == slug))
        if current_topic is None:
            raise HTTPException(404, "Текущая тема не найдена")
        track = db.scalar(
            select(Track).where(Track.id == track_id, Track.topic_id == current_topic.id)
        )
        if track is None:
            raise HTTPException(404, "Дорожка не найдена в этой теме")
        target_topic = db.get(Topic, topic_id)
        if target_topic is None:
            raise HTTPException(404, "Тема назначения не найдена")
        track.topic_id = target_topic.id
        db.commit()
    return RedirectResponse(f"/topic/{slug}", 303)

@app.post("/topic/{slug}/tracks/{track_id}/delete")
def delete_track(slug: str, track_id: int):
    with SessionLocal() as db:
        topic = db.scalar(select(Topic).where(Topic.slug == slug))
        if topic is None:
            raise HTTPException(404, "Тема не найдена")
        track = db.scalar(
            select(Track).where(Track.id == track_id, Track.topic_id == topic.id)
        )
        if track is None:
            raise HTTPException(404, "Дорожка не найдена в этой теме")
        db.delete(track)
        db.commit()
    return RedirectResponse(f"/topic/{slug}", 303)

def parse_transcript(transcript: str) -> list[dict[str, object]]:
    """Parse editable [start --> end] speaker: text lines."""
    result = []
    pattern = re.compile(r"^\[(?P<start>[0-9:.]+)\s*-->\s*(?P<end>[0-9:.]+)\]\s*(?:(?P<speaker>[^:]*):\s*)?(?P<text>.*)$")
    for line in transcript.splitlines():
        match = pattern.match(line.strip())
        if not match:
            if line.strip():
                result.append({"start": "", "end": "", "speaker": "", "text": line.strip()})
            continue
        result.append(match.groupdict())
    return result


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _set_job_status(job_id: int | None, status: str, track_id: int | None = None) -> None:
    if not job_id:
        return
    with SessionLocal() as db:
        job = db.get(TranscriptionJob, job_id)
        if job is None:
            return
        job.status = status
        if track_id is not None:
            job.track_id = track_id
        job.updated_at = _utc_now()
        db.commit()


@app.get("/admin/transcription/status")
def transcription_status():
    with SessionLocal() as db:
        jobs = db.scalars(
            select(TranscriptionJob).order_by(TranscriptionJob.id.desc()).limit(20)
        ).all()
        return JSONResponse({
            "jobs": [
                {"id": job.id, "type": job.job_type, "status": job.status}
                for job in jobs
            ]
        })


def parse_time_value(value: str) -> float | None:
    """Parse seconds, M:SS or H:MM:SS into seconds; empty string means "not set"."""
    value = value.strip().replace(",", ".")
    if not value:
        return None
    parts = value.split(":")
    if len(parts) > 3:
        raise ValueError
    numbers = [float(part) for part in parts]
    if any(part < 0 for part in numbers):
        raise ValueError
    if len(parts) == 1:
        return numbers[0]
    if len(parts) == 2:
        return numbers[0] * 60 + numbers[1]
    return numbers[0] * 3600 + numbers[1] * 60 + numbers[2]


def format_time_value(value: float | None) -> str:
    if value is None:
        return ""
    total = int(round(float(value)))
    return f"{total // 60}:{total % 60:02d}"


@app.post("/track/{slug}/playback-range")
def update_playback_range(slug: str, playback_start: str = Form(""), playback_end: str = Form("")):
    try:
        start = parse_time_value(playback_start)
        end = parse_time_value(playback_end)
    except ValueError:
        raise HTTPException(400, "Время: секунды или формат ЧЧ:ММ:СС")
    if start is not None and end is not None and end <= start:
        raise HTTPException(400, "Конец должен быть позже начала")
    with SessionLocal() as db:
        track = db.scalar(select(Track).where(Track.slug == slug))
        if track is None:
            raise HTTPException(404, "Дорожка не найдена")
        track.playback_start_seconds = start
        track.playback_end_seconds = end
        db.commit()
    return JSONResponse({"status": "saved"})


def _save_phrase_analysis(
    db,
    track_id: int,
    segment_index: int,
    text: str,
    status: str,
    result: dict | None = None,
    error: str = "",
) -> None:
    analysis = db.scalar(
        select(PhraseAnalysis).where(
            PhraseAnalysis.track_id == track_id,
            PhraseAnalysis.segment_index == segment_index,
        )
    )
    if analysis is None:
        analysis = PhraseAnalysis(track_id=track_id, segment_index=segment_index)
        db.add(analysis)
    analysis.phrase_hash = phrase_hash(text)
    analysis.status = status
    analysis.result = result
    analysis.error = error
    analysis.updated_at = _utc_now()


def analyze_track_job(track_id: int) -> None:
    with SessionLocal() as db:
        track = db.get(Track, track_id)
        if track is None:
            return
        segments = parse_transcript(track.transcript)
        track.analysis_status = "running"
        track.analysis_updated_at = _utc_now()
        db.commit()
        final_status = "completed"
        try:
            for index, segment in enumerate(segments):
                text = str(segment.get("text", "")).strip()
                if not text:
                    continue
                existing = db.scalar(
                    select(PhraseAnalysis).where(
                        PhraseAnalysis.track_id == track_id,
                        PhraseAnalysis.segment_index == index,
                    )
                )
                current_hash = phrase_hash(text)
                if existing and existing.phrase_hash == current_hash and existing.status == "done":
                    continue
                try:
                    result = analyze_phrase(text)
                    _save_phrase_analysis(db, track_id, index, text, "done", result)
                except Exception as exc:
                    logger.warning("Phrase analysis failed for track %s segment %s: %s", track_id, index, exc)
                    _save_phrase_analysis(db, track_id, index, text, "error", error=str(exc)[:1000])
                db.commit()
        except Exception:
            final_status = "failed"
            logger.exception("Phrase analysis job failed for track %s", track_id)
        track.analysis_status = final_status
        track.analysis_updated_at = _utc_now()
        db.commit()


def analyze_single_phrase_job(track_id: int, segment_index: int) -> None:
    with SessionLocal() as db:
        track = db.get(Track, track_id)
        if track is None:
            return
        segments = parse_transcript(track.transcript)
        if segment_index < 0 or segment_index >= len(segments):
            return
        text = str(segments[segment_index].get("text", "")).strip()
        if not text:
            return
        try:
            result = analyze_phrase(text)
            _save_phrase_analysis(db, track_id, segment_index, text, "done", result)
        except Exception as exc:
            logger.warning("Phrase analysis failed for track %s segment %s: %s", track_id, segment_index, exc)
            _save_phrase_analysis(db, track_id, segment_index, text, "error", error=str(exc)[:1000])
        db.commit()

@app.post("/track/{slug}/title")
def update_track_title(slug: str, title: str = Form(...)):
    title = title.strip()
    if not title:
        raise HTTPException(400, "Название дорожки не может быть пустым")
    if len(title) > 300:
        raise HTTPException(400, "Название не должно превышать 300 символов")
    with SessionLocal() as db:
        track = db.scalar(select(Track).where(Track.slug == slug))
        if track is None:
            raise HTTPException(404, "Дорожка не найдена")
        track.title = title
        db.commit()
    return RedirectResponse(f"/track/{slug}", 303)

@app.get("/track/{slug}", response_class=HTMLResponse)
def track_page(request: Request, slug: str):
    with SessionLocal() as db:
        track = db.scalar(
            select(Track).options(selectinload(Track.topic)).where(Track.slug == slug)
        )
        if track is None:
            raise HTTPException(404)
        analyses = {
            row.segment_index: {
                "status": row.status,
                "result": row.result or {},
                "error": row.error or "",
            }
            for row in db.scalars(select(PhraseAnalysis).where(PhraseAnalysis.track_id == track.id))
        }
    segments = parse_transcript(track.transcript)
    speakers = []
    for segment in segments:
        speaker = str(segment.get("speaker", "")).strip()
        if speaker and speaker not in speakers:
            speakers.append(speaker)
    return templates.TemplateResponse(
        request=request,
        name="track.html",
        context={
            "track": track,
            "segments": segments,
            "speakers": speakers,
            "analyses": analyses,
            "analysis_enabled": is_analysis_enabled(),
            "playback_start_text": format_time_value(
                float(track.playback_start_seconds) if track.playback_start_seconds is not None else None
            ),
            "playback_end_text": format_time_value(
                float(track.playback_end_seconds) if track.playback_end_seconds is not None else None
            ),
            "playback_start_value": "" if track.playback_start_seconds is None else f"{float(track.playback_start_seconds):.3f}",
            "playback_end_value": "" if track.playback_end_seconds is None else f"{float(track.playback_end_seconds):.3f}",
        },
    )

@app.get("/track/{slug}/analysis/status")
def analysis_status(slug: str):
    with SessionLocal() as db:
        track = db.scalar(select(Track).where(Track.slug == slug))
        if track is None:
            raise HTTPException(404, "Дорожка не найдена")
        segments = parse_transcript(track.transcript)
        analyses = {
            row.segment_index: row
            for row in db.scalars(select(PhraseAnalysis).where(PhraseAnalysis.track_id == track.id))
        }
        return JSONResponse({
            "enabled": is_analysis_enabled(),
            "status": track.analysis_status or "",
            "total": len(segments),
            "analyses": [
                {
                    "index": index,
                    "status": analyses[index].status if index in analyses else "",
                    "result": analyses[index].result or {} if index in analyses else {},
                    "error": analyses[index].error or "" if index in analyses else "",
                }
                for index in range(len(segments))
            ],
        })


@app.post("/track/{slug}/analysis")
def start_track_analysis(slug: str, background_tasks: BackgroundTasks):
    if not is_analysis_enabled():
        raise HTTPException(503, "Разбор фраз не настроен: укажите LLM_API_KEY")
    with SessionLocal() as db:
        track = db.scalar(select(Track).where(Track.slug == slug))
        if track is None:
            raise HTTPException(404, "Дорожка не найдена")
        if track.analysis_status == "running":
            return JSONResponse({"status": "running"}, status_code=409)
        track.analysis_status = "running"
        track.analysis_updated_at = _utc_now()
        db.commit()
        track_id = track.id
    background_tasks.add_task(analyze_track_job, track_id)
    return JSONResponse({"status": "running"})


@app.post("/track/{slug}/analysis/{segment_index}")
def start_phrase_analysis(slug: str, segment_index: int, background_tasks: BackgroundTasks):
    if not is_analysis_enabled():
        raise HTTPException(503, "Разбор фраз не настроен: укажите LLM_API_KEY")
    with SessionLocal() as db:
        track = db.scalar(select(Track).where(Track.slug == slug))
        if track is None:
            raise HTTPException(404, "Дорожка не найдена")
        segments = parse_transcript(track.transcript)
        if segment_index < 0 or segment_index >= len(segments):
            raise HTTPException(404, "Фраза не найдена")
        if track.analysis_status == "running":
            raise HTTPException(409, "Разбор всей дорожки уже выполняется")
        existing = db.scalar(
            select(PhraseAnalysis).where(
                PhraseAnalysis.track_id == track.id,
                PhraseAnalysis.segment_index == segment_index,
            )
        )
        if existing is not None and existing.status == "pending":
            return JSONResponse({"status": "pending"}, status_code=409)
        text = str(segments[segment_index].get("text", "")).strip()
        if not text:
            raise HTTPException(400, "Нельзя разобрать пустую фразу")
        _save_phrase_analysis(db, track.id, segment_index, text, "pending")
        db.commit()
        track_id = track.id
    background_tasks.add_task(analyze_single_phrase_job, track_id, segment_index)
    return JSONResponse({"status": "pending"})


@app.post("/track/{slug}/speakers")
def update_speakers(slug: str, speakers_json: str = Form(...)):
    try:
        speakers = json.loads(speakers_json)
        if not isinstance(speakers, list):
            raise ValueError
    except (json.JSONDecodeError, ValueError):
        raise HTTPException(400, "Некорректный список персонажей")

    rename = {}
    for item in speakers:
        if not isinstance(item, dict):
            raise HTTPException(400, "Некорректный персонаж")
        old = str(item.get("old", "")).strip()
        new = str(item.get("new", "")).strip()
        if new:
            if new in rename.values() and old != new:
                raise HTTPException(400, "Имена персонажей должны быть уникальными")
            rename[old] = new

    with SessionLocal() as db:
        track = db.scalar(select(Track).where(Track.slug == slug))
        if not track:
            raise HTTPException(404, "Дорожка не найдена")
        parsed_segments = parse_transcript(track.transcript)
        existing_speakers = {
            str(segment.get("speaker", "")).strip()
            for segment in parsed_segments
            if str(segment.get("speaker", "")).strip()
        }
        for old, new in rename.items():
            if old and old != new:
                existing_speakers.discard(old)
            existing_speakers.add(new)

        lines = []
        for segment in parsed_segments:
            old_speaker = str(segment.get("speaker", ""))
            speaker = rename.get(old_speaker, old_speaker)
            label = f"{speaker}: " if speaker else ""
            lines.append(f"[{segment.get('start', '')} --> {segment.get('end', '')}] {label}{segment.get('text', '')}")
        represented_speakers = {
            rename.get(str(segment.get("speaker", "")), str(segment.get("speaker", "")))
            for segment in parsed_segments
            if str(segment.get("text", "")).strip()
        }
        for speaker in sorted(existing_speakers - represented_speakers, key=str.casefold):
            lines.append(f"[0 --> 0] {speaker}: ")
        track.transcript = "\n".join(lines)
        db.commit()
    return RedirectResponse(f"/track/{slug}", 303)

@app.post("/track/{slug}/transcript")
def update_transcript(
    slug: str,
    segments_json: str = Form(...),
):
    try:
        segments = json.loads(segments_json)
        if not isinstance(segments, list):
            raise ValueError
    except (json.JSONDecodeError, ValueError):
        raise HTTPException(400, "Некорректный формат расшифровки")

    with SessionLocal() as db:
        existing_track = db.scalar(select(Track).where(Track.slug == slug))
    if not existing_track:
        raise HTTPException(404, "Дорожка не найдена")
    registered_speakers = {
        str(segment.get("speaker", "")).strip()
        for segment in parse_transcript(existing_track.transcript)
        if not str(segment.get("text", "")).strip() and str(segment.get("speaker", "")).strip()
    }

    lines = []
    represented_speakers = set()
    for segment in segments:
        if not isinstance(segment, dict):
            raise HTTPException(400, "Некорректный отрывок расшифровки")
        start = str(segment.get("start", "")).strip()
        end = str(segment.get("end", "")).strip()
        speaker = str(segment.get("speaker", "")).strip()
        text = str(segment.get("text", "")).strip()
        if not start or not end or not text:
            raise HTTPException(400, "Начало, конец и текст каждого отрывка обязательны")
        def seconds(value: str) -> float:
            parts = value.split(":")
            if len(parts) == 1:
                return float(parts[0])
            if len(parts) == 2:
                return float(parts[0]) * 60 + float(parts[1])
            if len(parts) == 3:
                return float(parts[0]) * 3600 + float(parts[1]) * 60 + float(parts[2])
            raise ValueError
        try:
            start_seconds = seconds(start)
            end_seconds = seconds(end)
        except ValueError:
            raise HTTPException(400, "Время: секунды или формат ЧЧ:ММ:СС")
        if start_seconds < 0 or end_seconds < start_seconds:
            raise HTTPException(400, "Проверьте интервалы времени")
        if speaker:
            represented_speakers.add(speaker)
        label = f"{speaker}: " if speaker else ""
        lines.append(f"[{start} --> {end}] {label}{text}")

    for speaker in sorted(registered_speakers - represented_speakers, key=str.casefold):
        lines.append(f"[0 --> 0] {speaker}: ")

    with SessionLocal() as db:
        track = db.scalar(select(Track).where(Track.slug == slug))
        if not track: raise HTTPException(404, "Дорожка не найдена")
        track.transcript = "\n".join(lines)
        db.commit()
    return RedirectResponse(f"/track/{slug}", 303)
@app.get("/track/{slug}/audio")
def audio(slug: str, request: Request):
    with SessionLocal() as db: track = db.scalar(select(Track).where(Track.slug == slug))
    if not track or not track.audio_data: raise HTTPException(404)
    audio_data = track.audio_data
    total = len(audio_data)
    range_header = request.headers.get("range")
    if not range_header:
        return Response(audio_data, media_type=track.audio_mime, headers={"Accept-Ranges": "bytes"})
    match = re.fullmatch(r"bytes=(\d*)-(\d*)", range_header.strip())
    if not match or (match.group(1) == "" and match.group(2) == ""):
        return Response(status_code=416, headers={"Content-Range": f"bytes */{total}", "Accept-Ranges": "bytes"})
    start_text, end_text = match.groups()
    if start_text:
        start = int(start_text)
        end = int(end_text) if end_text else total - 1
    else:
        length = int(end_text)
        start = max(total - length, 0)
        end = total - 1
    if start >= total or end < start:
        return Response(status_code=416, headers={"Content-Range": f"bytes */{total}", "Accept-Ranges": "bytes"})
    end = min(end, total - 1)
    content = audio_data[start:end + 1]
    return Response(
        content,
        status_code=206,
        media_type=track.audio_mime,
        headers={
            "Accept-Ranges": "bytes",
            "Content-Range": f"bytes {start}-{end}/{total}",
        },
    )
@app.get("/admin/settings", response_class=HTMLResponse)
def database_settings_page(request: Request, message: str = ""):
    settings = runtime_settings()
    current_url = database_url()
    backup_dir = Path(os.getenv("DB_BACKUP_DIR", "/app/runtime/backups"))
    backups = sorted(backup_dir.glob("*.dump"), key=lambda path: path.stat().st_mtime, reverse=True) if backup_dir.exists() else []
    safe_url = current_url.split("@")[-1] if "@" in current_url else current_url
    backup_enabled = bool(settings.get("backup_enabled"))
    now = datetime.now().astimezone()
    next_backup = (now.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(days=1)).strftime("%d.%m.%Y %H:%M")
    return templates.TemplateResponse(
        request=request,
        name="settings.html",
        context={
            "message": message,
            "db_url": settings.get("url", ""),
            "default_db_url": default_database_url(),
            "using_runtime_url": bool(settings.get("url")),
            "safe_url": safe_url,
            "backup_enabled": backup_enabled,
            "next_backup": next_backup,
            "last_backup": backups[0].name if backups else "—",
            "backup_files": backups,
        },
    )


@app.post("/admin/settings/database")
def save_database_settings(
    database_url_value: str = Form(""),
    action: str = Form("save"),
):
    if action == "default":
        from .db import RUNTIME_CONFIG
        try:
            configure_database(default_database_url())
            init_db()
            RUNTIME_CONFIG.unlink(missing_ok=True)
        except Exception as exc:
            logger.exception("Unable to switch to the default database")
            raise HTTPException(400, "Не удалось подключиться к базе данных по умолчанию") from exc
        return RedirectResponse("/admin/settings?message=Подключение+к+базе+по+умолчанию+восстановлено", 303)

    url = database_url_value.strip()
    if not url.startswith(("postgresql://", "postgresql+psycopg://")):
        raise HTTPException(400, "Укажите PostgreSQL URL (postgresql:// или postgresql+psycopg://)")
    try:
        configure_database(url)
        init_db()
    except Exception as exc:
        logger.exception("Unable to switch database")
        raise HTTPException(400, "Не удалось подключиться или инициализировать базу данных") from exc
    return RedirectResponse("/admin/settings?message=Подключение+сохранено", 303)


@app.post("/admin/settings/backup")
def update_backup_settings(
    enabled: str = Form(""),
    interval_hours: int = Form(24),
):
    settings = runtime_settings()
    settings["backup_enabled"] = enabled == "on"
    save_runtime_settings(settings)
    return RedirectResponse("/admin/settings?message=Настройки+backup+сохранены", 303)


@app.get("/admin/settings/backup/download")
def download_database_backup():
    backup_dir = Path(os.getenv("DB_BACKUP_DIR", "/app/runtime/backups"))
    backup_dir.mkdir(parents=True, exist_ok=True)
    filename = f"database-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}.dump"
    env = os.environ.copy()
    env["PGPASSWORD"] = _database_password(database_url())
    try:
        result = subprocess.run(
            ["pg_dump", "--format=custom", "--no-owner", "--no-privileges", "--file", str(backup_dir / filename), _pg_dump_url(database_url())],
            env=env,
            capture_output=True,
            text=True,
            timeout=3600,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        logger.exception("Database dump failed")
        raise HTTPException(500, "Не удалось создать резервную копию") from exc
    if result.returncode:
        logger.error("pg_dump failed: %s", result.stderr)
        raise HTTPException(500, "Не удалось создать резервную копию")
    from fastapi.responses import FileResponse
    return FileResponse(backup_dir / filename, filename=filename, media_type="application/octet-stream")


def _database_password(url: str) -> str:
    from sqlalchemy.engine import make_url
    return make_url(url).password or ""


def _pg_dump_url(url: str) -> str:
    from sqlalchemy.engine import make_url
    parsed = make_url(url)
    if parsed.drivername == "postgresql+psycopg":
        return parsed.set(drivername="postgresql").render_as_string(hide_password=False)
    return url


@app.get("/admin", response_class=HTMLResponse)
def admin(request: Request):
    with SessionLocal() as db:
        topic_rows = db.execute(
            select(Topic, func.count(Track.id).label("track_count"))
            .outerjoin(Track)
            .group_by(Topic.id)
            .order_by(Topic.name)
        ).all()
        topics = [
            {
                "topic": topic,
                "track_count": count,
                "has_tracks": count > 0,
                "has_banner": bool(topic.banner_data),
                "banner_mime": topic.banner_mime,
            }
            for topic, count in topic_rows
        ]
    return templates.TemplateResponse(request=request, name="admin.html", context={"topics": topics})
@app.post("/admin/topics")
def add_topic(name: str = Form(...)):
    with SessionLocal() as db: db.add(Topic(name=name.strip(), slug=slugify(name))); db.commit()
    return RedirectResponse("/admin", 303)
@app.post("/admin/topics/{topic_id}/delete")
def delete_topic(topic_id: int):
    with SessionLocal() as db:
        topic = db.get(Topic, topic_id)
        if not topic or topic.is_system:
            raise HTTPException(409, "Main topic cannot be deleted")
        if db.scalar(select(Track.id).where(Track.topic_id == topic_id).limit(1)):
            raise HTTPException(409, "Topic with content cannot be deleted")
        db.delete(topic); db.commit()
    return RedirectResponse("/admin", 303)
def transcribe_audio_job(audio_data: bytes, filename: str, topic_id: int, source_url: str = "", job_id: int | None = None) -> None:
    """Transcribe an MP3 payload and persist its audio and transcript."""
    from app.config import load_config
    from app.diarize import load_pipeline
    from app.main import transcribe_file
    from app.asr import load_model

    try:
        config = load_config()
        pipeline = load_pipeline(config)
        whisper_model = load_model(config)
        safe_filename = Path(unquote(filename)).name
        title = Path(safe_filename).stem.strip() or "Uploaded audio"
        with tempfile.TemporaryDirectory(prefix="yt-content-upload-") as tmp_dir:
            audio_path = Path(tmp_dir) / f"{slugify(title)}.mp3"
            audio_path.write_bytes(audio_data)
            phrases, language = transcribe_file(audio_path, config, whisper_model, pipeline)
            transcript = "\n".join(
                f"[{phrase.start:.3f} --> {phrase.end:.3f}] {phrase.speaker}: {phrase.text}"
                for phrase in phrases
            )
            with SessionLocal() as db:
                topic = db.get(Topic, topic_id) or db.scalar(select(Topic).where(Topic.slug == "main"))
                if topic is None:
                    raise RuntimeError("Default Main topic was not initialized")
                base_slug = slugify(title)
                slug = base_slug
                suffix = 2
                while db.scalar(select(Track.id).where(Track.slug == slug)) is not None:
                    slug = f"{base_slug}-{suffix}"
                    suffix += 1
                new_track = Track(
                    topic_id=topic.id,
                    title=title,
                    slug=slug,
                    source_url=source_url or None,
                    description="",
                    language=language,
                    transcript=transcript,
                    audio_data=audio_data,
                    audio_mime="audio/mpeg",
                    is_published=True,
                )
                db.add(new_track)
                db.commit()
        _set_job_status(job_id, "completed", new_track.id)
        logger.info("Uploaded audio transcription saved: %s", title)
    except Exception:
        _set_job_status(job_id, "failed")
        logger.exception("Uploaded audio transcription job failed")


def transcribe_youtube_job(source_url: str, topic_id: int, job_id: int | None = None) -> None:
    """Download and transcribe a YouTube URL, then persist the complete result."""
    from app.config import load_config
    from app.diarize import load_pipeline
    from app.main import transcribe_file
    from app.youtube import correct_phrases_with_subtitles, download_audio_and_subtitles, is_youtube_url, parse_youtube_subtitles
    from app.asr import load_model

    if not is_youtube_url(source_url):
        logger.error("Rejected non-YouTube URL submitted to transcription job")
        return

    try:
        config = load_config()
        pipeline = load_pipeline(config)
        whisper_model = load_model(config)
        with tempfile.TemporaryDirectory(prefix="yt-content-") as tmp_dir:
            audio_path, subtitles_path = download_audio_and_subtitles(source_url, Path(tmp_dir))
            phrases, language = transcribe_file(audio_path, config, whisper_model, pipeline)
            subtitles = parse_youtube_subtitles(subtitles_path)
            if subtitles:
                phrases = correct_phrases_with_subtitles(phrases, subtitles, correct_transcript_phrase)
            transcript = "\n".join(
                f"[{phrase.start:.3f} --> {phrase.end:.3f}] {phrase.speaker}: {phrase.text}"
                for phrase in phrases
            )
            title = audio_path.stem.strip() or "YouTube track"
            with SessionLocal() as db:
                topic = db.get(Topic, topic_id) or db.scalar(select(Topic).where(Topic.slug == "main"))
                if topic is None:
                    raise RuntimeError("Default Main topic was not initialized")
                base_slug = slugify(title)
                slug = base_slug
                suffix = 2
                while db.scalar(select(Track.id).where(Track.slug == slug)) is not None:
                    slug = f"{base_slug}-{suffix}"
                    suffix += 1
                new_track = Track(
                    topic_id=topic.id,
                    title=title,
                    slug=slug,
                    source_url=source_url,
                    description="",
                    language=language,
                    transcript=transcript,
                    audio_data=audio_path.read_bytes(),
                    audio_mime="audio/mpeg",
                    is_published=True,
                )
                db.add(new_track)
                db.commit()
        _set_job_status(job_id, "completed", new_track.id)
        logger.info("YouTube transcription saved: %s", source_url)
    except Exception:
        _set_job_status(job_id, "failed")
        logger.exception("YouTube transcription job failed for submitted URL")

@app.post("/admin/tracks")
def add_track(
    background_tasks: BackgroundTasks,
    source_url: str = Form(...),
    topic_id: int = Form(...),
):
    from app.youtube import is_youtube_url

    source_url = source_url.strip()
    if not is_youtube_url(source_url):
        raise HTTPException(400, "Введите корректную ссылку на YouTube")
    with SessionLocal() as db:
        topic = db.get(Topic, topic_id)
        if topic is None:
            raise HTTPException(404, "Тема не найдена")
        job = TranscriptionJob(job_type="youtube", source=source_url, status="running")
        db.add(job)
        db.commit()
        job_id = job.id
    background_tasks.add_task(transcribe_youtube_job, source_url, topic_id, job_id)
    return RedirectResponse("/admin", 303)

@app.post("/admin/tracks/upload")
async def upload_audio_track(
    background_tasks: BackgroundTasks,
    audio_file: UploadFile = File(...),
    topic_id: int = Form(...),
):
    filename = Path(unquote(audio_file.filename or "audio.mp3")).name
    if Path(filename).suffix.lower() != ".mp3":
        raise HTTPException(400, "Загрузите файл с расширением .mp3")
    if audio_file.content_type not in {"audio/mpeg", "audio/mp3", "application/octet-stream"}:
        raise HTTPException(400, "Загруженный файл не распознан как MP3")
    audio_data = await audio_file.read(100 * 1024 * 1024 + 1)
    if not audio_data or len(audio_data) > 100 * 1024 * 1024:
        raise HTTPException(400, "Размер MP3 должен быть до 100 МБ")
    if not audio_data.startswith(b"ID3") and not (
        len(audio_data) >= 2 and audio_data[0] == 0xFF and (audio_data[1] & 0xE0) == 0xE0
    ):
        raise HTTPException(400, "Файл не имеет сигнатуры MP3")
    with SessionLocal() as db:
        if db.get(Topic, topic_id) is None:
            raise HTTPException(404, "Тема не найдена")
        job = TranscriptionJob(job_type="upload", source=filename, status="running")
        db.add(job)
        db.commit()
        job_id = job.id
    background_tasks.add_task(transcribe_audio_job, audio_data, filename, topic_id, "", job_id)
    return RedirectResponse("/admin", 303)
