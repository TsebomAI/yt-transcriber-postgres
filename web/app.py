from __future__ import annotations
import re
from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from sqlalchemy import select
from .db import SessionLocal, Topic, Track, init_db
app = FastAPI(title="YT Transcriber Content")
app.mount("/static", StaticFiles(directory="web/static"), name="static")
templates = Jinja2Templates(directory="web/templates")
def slugify(value: str) -> str:
    value = re.sub(r"[^\w\s-]", "", value.lower(), flags=re.UNICODE).strip()
    return re.sub(r"[-\s]+", "-", value) or "item"
@app.on_event("startup")
def startup(): init_db()
@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    with SessionLocal() as db: topics = db.scalars(select(Topic).order_by(Topic.is_system.desc(), Topic.name)).all()
    return templates.TemplateResponse(request=request, name="home.html", context={"topics": topics})
@app.get("/topic/{slug}", response_class=HTMLResponse)
def topic_page(request: Request, slug: str):
    with SessionLocal() as db:
        topic = db.scalar(select(Topic).where(Topic.slug == slug)); tracks = list(topic.tracks) if topic else []
    if not topic: raise HTTPException(404)
    return templates.TemplateResponse(request=request, name="topic.html", context={"topic": topic, "tracks": tracks})
@app.get("/track/{slug}", response_class=HTMLResponse)
def track_page(request: Request, slug: str):
    with SessionLocal() as db: track = db.scalar(select(Track).where(Track.slug == slug))
    if not track: raise HTTPException(404)
    return templates.TemplateResponse(request=request, name="track.html", context={"track": track})
@app.get("/track/{slug}/audio")
def audio(slug: str):
    with SessionLocal() as db: track = db.scalar(select(Track).where(Track.slug == slug))
    if not track or not track.audio_data: raise HTTPException(404)
    return Response(track.audio_data, media_type=track.audio_mime)
@app.get("/admin", response_class=HTMLResponse)
def admin(request: Request):
    with SessionLocal() as db:
        topics = db.scalars(select(Topic).order_by(Topic.name)).all(); tracks = db.scalars(select(Track).order_by(Track.id.desc())).all()
    return templates.TemplateResponse(request=request, name="admin.html", context={"topics": topics, "tracks": tracks})
@app.post("/admin/topics")
def add_topic(name: str = Form(...)):
    with SessionLocal() as db: db.add(Topic(name=name.strip(), slug=slugify(name))); db.commit()
    return RedirectResponse("/admin", 303)
@app.post("/admin/topics/{topic_id}/delete")
def delete_topic(topic_id: int):
    with SessionLocal() as db:
        topic = db.get(Topic, topic_id)
        if not topic or topic.is_system or topic.tracks: raise HTTPException(409, "Main or topic with content cannot be deleted")
        db.delete(topic); db.commit()
    return RedirectResponse("/admin", 303)
@app.post("/admin/tracks")
def add_track(title: str = Form(...), topic_id: int = Form(...), transcript: str = Form(""), description: str = Form(""), source_url: str = Form("")):
    with SessionLocal() as db:
        slug = slugify(title)
        if db.scalar(select(Track).where(Track.slug == slug)): slug = f"{slug}-{db.scalar(select(Track.id).order_by(Track.id.desc())) + 1}"
        db.add(Track(title=title.strip(), slug=slug, topic_id=topic_id, transcript=transcript, description=description, source_url=source_url)); db.commit()
    return RedirectResponse("/admin", 303)
