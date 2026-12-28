"""Поиск аудиофайлов и конвертация через ffmpeg."""
from __future__ import annotations

import logging
import subprocess
from pathlib import Path

logger = logging.getLogger(__name__)


def find_audio_files(directory: Path, extensions) -> list[Path]:
    """Возвращает аудиофайлы из каталога (без рекурсии), отсортированные по имени."""
    if not directory.is_dir():
        raise FileNotFoundError(f"Каталог не найден: {directory}")
    lowered = tuple(ext.lower() for ext in extensions)
    files = [
        path
        for path in sorted(directory.iterdir(), key=lambda item: item.name.lower())
        if path.is_file() and path.suffix.lower() in lowered
    ]
    return files


def convert_to_wav(source: Path, target: Path) -> None:
    """Конвертирует аудио в mono WAV 16 кГц (формат, который ждёт pyannote)."""
    command = [
        "ffmpeg",
        "-nostdin",
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(source),
        "-ar",
        "16000",
        "-ac",
        "1",
        "-c:a",
        "pcm_s16le",
        str(target),
    ]
    logger.debug("Конвертация: %s -> %s", source, target)
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        stderr = (result.stderr or "").strip()
        raise RuntimeError(f"ffmpeg не смог обработать {source}: {stderr}")