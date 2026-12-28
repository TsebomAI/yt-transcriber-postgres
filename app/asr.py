"""Распознавание речи: faster-whisper (Word-level timestamps).

Тяжёлые зависимости импортируются лениво, чтобы модуль можно было
импортировать без установленных ML-библиотек (например, для тестов).
"""
from __future__ import annotations

import logging
from pathlib import Path

from .alignment import Word
from .config import Config

logger = logging.getLogger(__name__)


def load_model(config: Config):
    """Загружает модель Whisper (ленивый импорт faster_whisper)."""
    from faster_whisper import WhisperModel

    logger.info(
        "Загрузка модели Whisper %r (device=%s, compute_type=%s)…",
        config.whisper_model,
        config.device,
        config.compute_type,
    )
    return WhisperModel(
        config.whisper_model,
        device=config.device,
        compute_type=config.compute_type,
    )


def transcribe_words(model, audio_path: Path, config: Config) -> list[Word]:
    """Возвращает список слов с таймкодами (без спикеров)."""
    language = None if config.language in ("", "auto") else config.language

    segments, info = model.transcribe(
        str(audio_path),
        language=language,
        beam_size=config.beam_size,
        word_timestamps=True,
        vad_filter=config.vad_filter,
    )

    logger.info(
        "Язык: %s (уверенность %.2f), длительность %.1f c",
        info.language,
        info.language_probability,
        info.duration,
    )

    words: list[Word] = []
    for segment in segments:
        segment_words = getattr(segment, "words", None) or []
        for word in segment_words:
            words.append(
                Word(
                    start=float(word.start),
                    end=float(word.end),
                    text=word.word.strip(),
                )
            )
        if not segment_words and segment.text.strip():
            # запасной вариант: слово-заглушка на всю длину сегмента
            words.append(
                Word(start=float(segment.start), end=float(segment.end), text=segment.text.strip())
            )
    return words