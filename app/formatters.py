"""Форматирование результата: TXT, SRT, VTT и JSON."""
from __future__ import annotations

import json

from .alignment import Phrase

_MILLISECONDS_PER_HOUR = 3_600_000
_MILLISECONDS_PER_MINUTE = 60_000


def _to_milliseconds(seconds: float) -> int:
    return max(0, int(round(float(seconds) * 1000)))


def format_timestamp(seconds: float, separator: str = ".") -> str:
    """Форматирует секунды как ``HH:MM:SS.mmm`` (или ``HH:MM:SS,mmm``)."""
    total_ms = _to_milliseconds(seconds)
    hours = total_ms // _MILLISECONDS_PER_HOUR
    minutes = total_ms % _MILLISECONDS_PER_HOUR // _MILLISECONDS_PER_MINUTE
    secs = total_ms % _MILLISECONDS_PER_MINUTE // 1000
    millis = total_ms % 1000
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{separator}{millis:03d}"


def format_timestamp_srt(seconds: float) -> str:
    """Таймстемп для SRT (запятая как разделитель миллисекунд)."""
    return format_timestamp(seconds, separator=",")


def format_timestamp_vtt(seconds: float) -> str:
    """Таймстемп для WebVTT (точка как разделитель миллисекунд)."""
    return format_timestamp(seconds, separator=".")


def format_txt(phrases: list[Phrase], header: str | None = None) -> str:
    """Текст с разбивкой по фразам: ``[начало --> конец] Персонаж: реплика``."""
    lines: list[str] = []
    if header:
        lines.extend([header, ""])
    for phrase in phrases:
        lines.append(
            f"[{format_timestamp(phrase.start)} --> {format_timestamp(phrase.end)}] "
            f"{phrase.speaker}: {phrase.text}"
        )
    return "\n".join(lines) + "\n"


def _format_subtitles(phrases: list[Phrase], timestamp) -> str:
    blocks: list[str] = []
    for index, phrase in enumerate(phrases, start=1):
        blocks.append(
            f"{index}\n"
            f"{timestamp(phrase.start)} --> {timestamp(phrase.end)}\n"
            f"{phrase.speaker}: {phrase.text}\n"
        )
    return "\n".join(blocks)


def format_srt(phrases: list[Phrase]) -> str:
    """SubRip (.srt)."""
    return _format_subtitles(phrases, format_timestamp_srt) + "\n"


def format_vtt(phrases: list[Phrase]) -> str:
    """WebVTT (.vtt)."""
    return "WEBVTT\n\n" + _format_subtitles(phrases, format_timestamp_vtt) + "\n"


def format_json(
    phrases: list[Phrase],
    source: str | None = None,
    language: str | None = None,
) -> str:
    """JSON со всеми фразами (удобно для последующей обработки)."""
    payload = {
        "source": source,
        "language": language,
        "phrases": [
            {
                "start": round(phrase.start, 3),
                "end": round(phrase.end, 3),
                "start_text": format_timestamp(phrase.start),
                "end_text": format_timestamp(phrase.end),
                "speaker": phrase.speaker,
                "text": phrase.text,
            }
            for phrase in phrases
        ],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2) + "\n"