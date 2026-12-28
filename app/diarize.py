"""Разделение по спикерам: pyannote.audio (ленивый импорт torch/pyannote)."""
from __future__ import annotations

import logging
from pathlib import Path

from .alignment import Turn
from .config import Config

logger = logging.getLogger(__name__)

_HF_TOKEN_URL = "https://huggingface.co/settings/tokens"


def _describe_load_error(exc: Exception, model: str) -> str:
    """Понятное сообщение об ошибке загрузки пайплайна диаризации."""
    message = str(exc)
    lowered = message.lower()
    hint = (
        f"Не удалось загрузить модель диаризации {model!r}.\n"
        f"Возможные причины:\n"
        f"  1. Не задан HF_TOKEN (создайте токен: {_HF_TOKEN_URL});\n"
        f"  2. Не приняты условия использования модели — откройте\n"
        f"     https://huggingface.co/{model}\n"
        f"     и нажмите «Accept»/«Agree»;\n"
        f"  3. Нет доступа к сети huggingface.co.\n"
        f"Подробности: {message}"
    )
    if "401" in lowered or "unauthorized" in lowered:
        hint += "\n(Сервер отклонил токен — проверьте HF_TOKEN.)"
    elif "403" in lowered or "gated" in lowered or "forbidden" in lowered:
        hint += "\n(Доступ к модели закрыт — нужно принять условия на странице модели.)"
    return hint


def load_pipeline(config: Config):
    """Загружает пайплайн диаризации (ленивый импорт pyannote.audio)."""
    if not config.hf_token:
        raise RuntimeError(
            "HF_TOKEN не задан. Для модели диаризации нужен токен HuggingFace:\n"
            f"  1. Создайте токен: {_HF_TOKEN_URL}\n"
            f"  2. Откройте https://huggingface.co/{config.diarization_model} "
            "и примите условия использования.\n"
            "  3. Укажите HF_TOKEN в файле .env и перезапустите контейнер."
        )

    from pyannote.audio import Pipeline

    logger.info("Загрузка пайплайна диаризации %r…", config.diarization_model)
    try:
        pipeline = Pipeline.from_pretrained(
            config.diarization_model,
            token=config.hf_token,
        )
    except Exception as exc:  # noqa: BLE001 — конвертируем в понятную ошибку
        raise RuntimeError(_describe_load_error(exc, config.diarization_model)) from exc

    if config.device.startswith("cuda"):
        import torch

        pipeline.to(torch.device("cuda"))
    return pipeline


def _extract_turns(result) -> list[Turn]:
    """Извлекает рёбра диаризации из результата пайплайна.

    Поддерживаются оба варианта API pyannote.audio:
      * 4.x: результат со списком/атрибутом ``speaker_diarization``,
        итерация по которому даёт пары ``(segment, speaker_label)``;
      * 3.x: объект ``Annotation`` с ``itertracks(yield_label=True)``.
    """
    annotation = getattr(result, "speaker_diarization", None)
    if annotation is None:
        annotation = result

    # Вариант 3.x
    itertracks = getattr(annotation, "itertracks", None)
    if callable(itertracks):
        try:
            return [
                (float(turn.start), float(turn.end), str(label))
                for turn, _, label in itertracks(yield_label=True)
            ]
        except (TypeError, ValueError):
            pass

    # Вариант 4.x
    turns: list[Turn] = []
    for item in annotation:
        start, end, label = None, None, None
        if isinstance(item, tuple) and len(item) == 2:
            segment, speaker = item
            start, end = float(segment.start), float(segment.end)
            label = str(speaker)
        elif hasattr(item, "segment") and hasattr(item, "speaker"):
            start = float(item.segment.start)
            end = float(item.segment.end)
            label = str(item.speaker)
        else:
            logger.debug("Неизвестный формат элемента диаризации: %r", item)
            continue
        if label and start is not None and end is not None:
            turns.append((start, end, label))
    return turns


def _load_waveform(wav_path: Path) -> dict:
    """Загружает WAV (16-бит PCM) в память как waveform-словарь pyannote.

    Передача звука в памяти (``{'waveform': tensor, 'sample_rate': int}``)
    позволяет полностью обойти декодирование через torchcodec — его
    нативные библиотеки не всегда загружаются в контейнере.
    """
    import wave

    import numpy as np
    import torch

    with wave.open(str(wav_path), "rb") as wav_file:
        channels = wav_file.getnchannels()
        sample_width = wav_file.getsampwidth()
        sample_rate = wav_file.getframerate()
        raw = wav_file.readframes(wav_file.getnframes())

    if sample_width != 2:
        raise RuntimeError(
            f"Неожиданная разрядность WAV: {sample_width * 8} бит (ожидалось 16)"
        )

    samples = np.frombuffer(raw, dtype="<i2")
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    waveform = torch.from_numpy(samples.astype(np.float32) / 32768.0).unsqueeze(0)
    return {"waveform": waveform, "sample_rate": sample_rate, "uri": wav_path.stem}


def diarize(wav_path: Path, pipeline, config: Config) -> list[Turn]:
    """Возвращает список рёбер ``(start, end, метка_спикера)`` для WAV-файла."""
    kwargs: dict = {}
    if config.num_speakers is not None:
        kwargs["num_speakers"] = config.num_speakers
    if config.min_speakers is not None:
        kwargs["min_speakers"] = config.min_speakers
    if config.max_speakers is not None:
        kwargs["max_speakers"] = config.max_speakers

    logger.info("Диаризация: %s …", wav_path.name)
    payload = _load_waveform(wav_path)
    try:
        result = pipeline(payload, **kwargs)
    except TypeError as exc:
        if not kwargs:
            raise
        logger.warning(
            "Пайплайн не принял параметры %s (%s); повторяю диаризацию без них",
            ", ".join(sorted(kwargs)),
            exc,
        )
        result = pipeline(payload)
    turns = _extract_turns(result)

    speakers = sorted({label for _, _, label in turns})
    logger.info(
        "Диаризация: %d сегментов, спикеров: %s", len(turns), ", ".join(speakers) or "—"
    )
    return turns