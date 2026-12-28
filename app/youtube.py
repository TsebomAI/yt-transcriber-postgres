"""Скачивание аудио из YouTube через yt-dlp (MP3 максимального качества)."""
from __future__ import annotations

import logging
import shutil
import subprocess
import tempfile
from pathlib import Path
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

_YT_HOSTS = ("youtube.com", "youtu.be", "youtube-nocookie.com")


def is_youtube_url(url: str) -> bool:
    """Похожа ли строка на ссылку на YouTube (основные хосты, с поддоменами)."""
    try:
        parsed = urlparse((url or "").strip())
    except ValueError:
        return False
    if parsed.scheme not in ("http", "https"):
        return False
    host = (parsed.hostname or "").lower()
    return any(
        host == base or host.endswith(f".{base}") for base in _YT_HOSTS
    )


def build_download_command(url: str, output_template: str) -> list[str]:
    """Команда yt-dlp: только аудио ролика (без плейлиста), сконвертированное в MP3."""
    return [
        "yt-dlp",
        "--no-playlist",
        "-x",
        "--audio-format",
        "mp3",
        "--audio-quality",
        "0",
        "-o",
        output_template,
        url,
    ]


def download_audio(url: str, output_dir: Path) -> Path:
    """Скачивает аудио ролика в MP3 и возвращает путь к итоговому файлу.

    yt-dlp пишет во временный каталог (имя подставляет сам по шаблону
    ``%(title)s``), после чего файл переносится в ``output_dir``.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="yt-transcriber-") as tmp_dir:
        template = str(Path(tmp_dir) / "%(title)s.%(ext)s")
        command = build_download_command(url, template)

        logger.info("Скачивание аудио: %s", url)
        # вывод yt-dlp (прогресс) идёт прямо пользователю
        result = subprocess.run(command)
        if result.returncode != 0:
            raise RuntimeError(
                "yt-dlp не смог скачать аудио (код возврата "
                f"{result.returncode}). Проверьте ссылку и доступ к youtube.com."
            )

        candidates = sorted(Path(tmp_dir).glob("*.mp3"))
        if not candidates:
            raise RuntimeError("yt-dlp завершился, но MP3-файл не найден.")

        target = output_dir / candidates[0].name
        shutil.move(str(candidates[0]), str(target))

    logger.info("Аудио скачано: %s", target)
    return target