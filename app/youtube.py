"""Скачивание аудио из YouTube через yt-dlp (MP3 максимального качества)."""
from __future__ import annotations

import logging
import shutil
import subprocess
import json
from difflib import SequenceMatcher
import re
import tempfile
from pathlib import Path
from urllib.parse import urlparse

logger = logging.getLogger(__name__)


def _yt_dlp_base() -> list[str]:
    """Use the Node runtime explicitly; yt-dlp no longer assumes it by default."""
    return ["yt-dlp", "--js-runtimes", "node:/usr/bin/node"]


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


def download_audio_and_subtitles(url: str, output_dir: Path) -> tuple[Path, Path | None]:
    """Download audio and optionally one English subtitle track.

    Subtitle failures are deliberately non-fatal: YouTube may return 429 for
    one of several language aliases even when the audio download succeeded.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="yt-transcriber-") as tmp_dir:
        template = str(Path(tmp_dir) / "%(title)s.%(ext)s")
        audio_command = [
            *_yt_dlp_base(), "--no-playlist", "-x", "--audio-format", "mp3", "--audio-quality", "0",
            "-o", template, url,
        ]
        logger.info("Скачивание аудио: %s", url)
        result = subprocess.run(audio_command)
        if result.returncode != 0:
            logger.warning("Основной YouTube-клиент не скачал аудио; пробуем резервный клиент")
            fallback_command = [
                *_yt_dlp_base(), "--extractor-args", "youtube:player_client=web_safari,web_embedded",
                "--no-playlist", "-x", "--audio-format", "mp3", "--audio-quality", "0",
                "-o", template, url,
            ]
            result = subprocess.run(fallback_command)
        if result.returncode != 0:
            raise RuntimeError(f"yt-dlp не смог скачать аудио (код возврата {result.returncode}).")
        candidates = sorted(Path(tmp_dir).glob("*.mp3"))
        if not candidates:
            raise RuntimeError("yt-dlp завершился, но MP3-файл не найден.")

        # Official subtitles are preferred. If unavailable, try auto captions.
        subtitle_candidates: list[Path] = []
        for auto in (False, True):
            subtitle_command = [
                *_yt_dlp_base(), "--no-playlist", "--skip-download", "--sub-langs", "en",
                "--sub-format", "json3/vtt/srt", "-o", template,
            ]
            if auto:
                subtitle_command.append("--write-auto-subs")
            else:
                subtitle_command.append("--write-subs")
            subtitle_command.append(url)
            subtitle_result = subprocess.run(subtitle_command)
            subtitle_candidates = sorted(
                path for path in Path(tmp_dir).iterdir()
                if path.suffix.lower() in {".json3", ".vtt", ".srt"}
            )
            if subtitle_result.returncode == 0 and subtitle_candidates:
                break
            subtitle_candidates = []

        audio_target = output_dir / candidates[0].name
        subtitle_target = output_dir / subtitle_candidates[0].name if subtitle_candidates else None
        shutil.move(str(candidates[0]), str(audio_target))
        if subtitle_target:
            shutil.move(str(subtitle_candidates[0]), str(subtitle_target))
    logger.info("Аудио скачано: %s; субтитры: %s", audio_target, subtitle_target or "нет")
    return audio_target, subtitle_target


def parse_youtube_subtitles(path: Path | None) -> list[tuple[float, float, str]]:
    if path is None or not path.exists():
        return []
    if path.suffix.lower() == ".json3":
        data = json.loads(path.read_text(encoding="utf-8"))
        result = []
        for event in data.get("events", []):
            if not event.get("segs"):
                continue
            text = "".join(str(seg.get("utf8", "")) for seg in event["segs"]).strip()
            if text and event.get("tStartMs") is not None:
                start = float(event["tStartMs"]) / 1000
                result.append((start, start + float(event.get("dDurationMs", 0)) / 1000, text))
        return result
    text = path.read_text(encoding="utf-8", errors="replace")
    result = []
    if path.suffix.lower() == ".srt":
        blocks = re.split(r"\n\s*\n", text)
        for block in blocks:
            lines = block.strip().splitlines()
            if len(lines) >= 3 and " --> " in lines[1]:
                timing, *caption = lines[1:]
                start, end = timing.split(" --> ")[:2]
                result.append((_subtitle_time(start), _subtitle_time(end), " ".join(caption)))
    else:
        for match in re.finditer(r"<p t=\"(\d+)\" d=\"(\d+)\"[^>]*>(.*?)</p>", text, re.S):
            caption = re.sub(r"<[^>]+>", "", match.group(3)).replace("&amp;", "&").strip()
            result.append((int(match.group(1)) / 1000, (int(match.group(1)) + int(match.group(2))) / 1000, caption))
    return result


def _subtitle_time(value: str) -> float:
    value = value.replace(",", ".")
    parts = [float(part) for part in value.split(":")]
    return parts[0] * 3600 + parts[1] * 60 + parts[2]


def correct_phrases_with_subtitles(phrases, subtitles, corrector):
    """Use YouTube text only inside our timed speaker segments; never change speakers/times."""
    from dataclasses import replace
    corrected_phrases = []
    for phrase in phrases:
        nearby = [text for start, end, text in subtitles if end > phrase.start and start < phrase.end]
        reference = " ".join(dict.fromkeys(nearby))
        similar = bool(reference) and SequenceMatcher(None, phrase.text.casefold(), reference.casefold()).ratio() >= 0.45
        corrected = corrector(phrase.text, reference) if similar else phrase.text
        corrected_phrases.append(replace(phrase, text=corrected or phrase.text))
    return corrected_phrases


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