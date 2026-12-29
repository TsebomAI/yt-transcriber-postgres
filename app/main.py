"""Оркестрация: ссылка на YouTube -> MP3 -> диаризация + ASR -> расшифровка TXT."""
from __future__ import annotations

import argparse
import logging
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

from .alignment import (
    apply_speaker_names,
    assign_speakers,
    build_phrases,
    smooth_speaker_boundaries,
)
from .asr import load_model, transcribe_words
from .audio import convert_to_wav
from .config import Config, ConfigError, load_config
from .diarize import diarize, load_pipeline
from .formatters import format_json, format_srt, format_txt, format_vtt
from .youtube import download_audio, is_youtube_url

logger = logging.getLogger("yt-transcriber")


def _render(fmt: str, phrases, source_name: str, language: str | None) -> str:
    if fmt == "txt":
        return format_txt(phrases)
    if fmt == "srt":
        return format_srt(phrases)
    if fmt == "vtt":
        return format_vtt(phrases)
    if fmt == "json":
        return format_json(phrases, source=source_name, language=language)
    raise ValueError(f"Неизвестный формат вывода: {fmt}")


def transcribe_file(audio_path: Path, config: Config, whisper_model, pipeline):
    """Распознаёт аудио и возвращает структурированные фразы и язык."""
    logger.info("=" * 70)
    logger.info("Расшифровка: %s", audio_path.name)
    config.output_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="yt-transcriber-") as tmp_dir:
        wav_path = Path(tmp_dir) / "audio-16k.wav"
        convert_to_wav(audio_path, wav_path)
        turns = diarize(wav_path, pipeline, config)

    words = transcribe_words(whisper_model, audio_path, config)
    if not words:
        logger.warning("Речь в файле %s не обнаружена", audio_path.name)

    assigned = assign_speakers(words, turns)
    if config.smooth_boundaries:
        assigned = smooth_speaker_boundaries(assigned)
    phrases = build_phrases(
        assigned,
        pause_gap=config.pause_gap,
        max_duration=config.max_phrase_duration,
    )
    named = apply_speaker_names(phrases, config.speaker_names)

    language = config.language if config.language != "auto" else None
    return named, language


def process_file(audio_path: Path, config: Config, whisper_model, pipeline) -> list[Path]:
    """Обрабатывает один MP3-файл и возвращает список созданных файлов результата."""
    logger.info("=" * 70)
    logger.info("Расшифровка: %s", audio_path.name)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    named, language = transcribe_file(audio_path, config, whisper_model, pipeline)
    outputs: list[Path] = []
    for fmt in config.output_formats:
        target = config.output_dir / f"{audio_path.stem}.{fmt}"
        target.write_text(_render(fmt, named, audio_path.name, language), encoding="utf-8")
        outputs.append(target)
        logger.info("Записано: %s (фраз: %d)", target, len(named))
    return outputs


def prompt_url() -> str:
    """Запрашивает ссылку на ролик у пользователя (интерактивный режим)."""
    while True:
        try:
            url = input("Ссылка на ролик YouTube: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            raise
        if url:
            return url
        print("Ссылка пуста — попробуйте ещё раз.")


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        stream=sys.stderr,
    )

    parser = argparse.ArgumentParser(
        prog="yt-transcriber",
        description=(
            "Скачивает аудио ролика YouTube (MP3) и расшифровывает его с "
            "разделением по персонажам. Результат — пара файлов в каталоге "
            "вывода: <название>.mp3 и <название>.txt. Ссылка запрашивается "
            "при запуске или передаётся аргументом."
        ),
    )
    parser.add_argument("url", nargs="?", help="ссылка на ролик (если не указана — будет запрошена)")
    parser.add_argument("--output", help="каталог для результатов (перекрывает OUTPUT_DIR)")
    parser.add_argument("--language", help="язык: auto, en, de, … (перекрывает LANGUAGE)")
    parser.add_argument("--model", help="модель Whisper (перекрывает WHISPER_MODEL)")
    args = parser.parse_args(argv)

    # 1. Ссылка: аргумент командной строки или интерактивный запрос
    try:
        url = args.url or prompt_url()
    except (EOFError, KeyboardInterrupt):
        logger.error("Ссылка не указана")
        return 2

    if not is_youtube_url(url):
        logger.error(
            "Это не похоже на ссылку на YouTube: %s\n"
            "Ожидается URL вида https://www.youtube.com/watch?v=… или https://youtu.be/…",
            url,
        )
        return 2

    # 2. Конфигурация
    try:
        config = load_config()
    except ConfigError as exc:
        logger.error("Ошибка конфигурации: %s", exc)
        return 2

    if args.output:
        config = replace(config, output_dir=Path(args.output).expanduser())
    if args.language:
        config = replace(config, language=args.language.lower())
    if args.model:
        config = replace(config, whisper_model=args.model)

    try:
        config.output_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        logger.error("Не удалось создать каталог вывода %s: %s", config.output_dir, exc)
        return 2

    # 3. Модели (загружаются один раз; кэшируются в томе model-cache)
    try:
        pipeline = load_pipeline(config)
        whisper_model = load_model(config)
    except RuntimeError as exc:
        logger.error("%s", exc)
        return 2

    # 4. Скачать аудио (MP3) и расшифровать его
    try:
        mp3_path = download_audio(url, config.output_dir)
        process_file(mp3_path, config, whisper_model, pipeline)
    except RuntimeError as exc:
        logger.error("%s", exc)
        return 1
    except KeyboardInterrupt:
        logger.info("Остановлено пользователем")
        return 130

    logger.info("Готово. Результаты в каталоге: %s", config.output_dir)
    return 0