"""Конфигурация контейнера: все настройки берутся из переменных окружения."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

DEFAULT_INPUT_DIR = "/data/input"
DEFAULT_OUTPUT_DIR = "/data/output"

DEFAULT_AUDIO_EXTENSIONS = (
    ".mp3",
    ".wav",
    ".m4a",
    ".aac",
    ".flac",
    ".ogg",
    ".opus",
    ".wma",
)

VALID_OUTPUT_FORMATS = ("txt", "srt", "vtt", "json")

VALID_COMPUTE_TYPES = (
    "int8",
    "int8_float16",
    "int8_float32",
    "float16",
    "float32",
)

DEFAULT_DIARIZATION_MODEL = "pyannote/speaker-diarization-community-1"


class ConfigError(ValueError):
    """Некорректная конфигурация."""


@dataclass(frozen=True)
class SpeakerNames:
    """Правила подписи персонажей в расшифровке.

    * ``by_label``  — явное отображение метки диаризации в имя
      (``SPEAKER_00 -> Гамлет``);
    * ``ordered``   — имена по порядку появления персонажей в записи;
    * ``prefix``    — префикс для персонажей без явного имени
      (``Персонаж 1``, ``Персонаж 2``, ...).
    """

    by_label: dict[str, str] = field(default_factory=dict)
    ordered: tuple[str, ...] = ()
    prefix: str = "Персонаж"

    def display_name(self, label: str, appearance_index: int) -> str:
        """Имя персонажа для метки диаризации с учётом порядка появления."""
        name = self.by_label.get(label)
        if name:
            return name
        if 0 <= appearance_index < len(self.ordered):
            return self.ordered[appearance_index]
        return f"{self.prefix} {appearance_index + 1}"


def parse_speaker_names(raw: str) -> tuple[dict[str, str], tuple[str, ...]]:
    """Разбирает значение ``SPEAKER_NAMES``.

    Поддерживаются два формата:

    * отображение по меткам: ``"SPEAKER_00=Гамлет;SPEAKER_01=Клавдий"``;
    * список по порядку появления: ``"Гамлет,Клавдий"``.
    """
    raw = (raw or "").strip()
    if not raw:
        return {}, ()

    if "=" in raw:
        mapping: dict[str, str] = {}
        for chunk in raw.split(";"):
            chunk = chunk.strip()
            if not chunk:
                continue
            label, sep, name = chunk.partition("=")
            label, name = label.strip(), name.strip()
            if not sep or not label or not name:
                raise ConfigError(
                    f'Неверный формат SPEAKER_NAMES: "{chunk}" '
                    '(ожидается "МЕТКА=Имя", пары разделяются точкой с запятой)'
                )
            mapping[label] = name
        return mapping, ()

    names = tuple(part.strip() for part in raw.split(",") if part.strip())
    if not names:
        raise ConfigError("Не удалось разобрать SPEAKER_NAMES")
    return {}, names


def _value(env: Mapping[str, str], name: str, default: str = "") -> str:
    raw = env.get(name)
    if raw is None:
        return default
    raw = raw.strip()
    return raw if raw else default


def _int(
    env: Mapping[str, str],
    name: str,
    default: int | None = None,
    *,
    minimum: int | None = None,
) -> int | None:
    raw = _value(env, name, "")
    if not raw:
        return default
    try:
        number = int(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} должно быть целым числом, получено: {raw!r}") from exc
    if minimum is not None and number < minimum:
        raise ConfigError(f"{name} должно быть не меньше {minimum}, получено: {number}")
    return number


def _float(
    env: Mapping[str, str],
    name: str,
    default: float,
    *,
    minimum: float | None = None,
) -> float:
    raw = _value(env, name, "")
    if not raw:
        return default
    try:
        number = float(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} должно быть числом, получено: {raw!r}") from exc
    if minimum is not None and number < minimum:
        raise ConfigError(f"{name} должно быть не меньше {minimum}, получено: {number}")
    return number


def _choice(env: Mapping[str, str], name: str, allowed: tuple[str, ...], default: str) -> str:
    raw = _value(env, name, default).lower()
    if raw not in allowed:
        raise ConfigError(
            f"{name} должно быть одним из: {', '.join(allowed)}, получено: {raw!r}"
        )
    return raw


def _bool(env: Mapping[str, str], name: str, default: bool = True) -> bool:
    raw = _value(env, name, "")
    if not raw:
        return default
    return raw.lower() not in ("0", "false", "no", "off")


def _output_formats(env: Mapping[str, str]) -> tuple[str, ...]:
    raw = _value(env, "OUTPUT_FORMATS", "")
    if not raw:
        return ("txt",)
    formats = tuple(
        part.strip().lower() for part in raw.split(",") if part.strip()
    )
    unknown = [item for item in formats if item not in VALID_OUTPUT_FORMATS]
    if unknown:
        raise ConfigError(
            f"Неизвестные форматы вывода: {', '.join(unknown)}. "
            f"Допустимые: {', '.join(VALID_OUTPUT_FORMATS)}"
        )
    # сохраняем порядок, убираем дубликаты
    return tuple(dict.fromkeys(formats))


def _audio_extensions(env: Mapping[str, str]) -> tuple[str, ...]:
    raw = _value(env, "AUDIO_EXTENSIONS", "")
    if not raw:
        return DEFAULT_AUDIO_EXTENSIONS
    extensions = []
    for part in raw.split(","):
        part = part.strip().lower()
        if not part:
            continue
        extensions.append(part if part.startswith(".") else f".{part}")
    return tuple(extensions) or DEFAULT_AUDIO_EXTENSIONS


@dataclass(frozen=True)
class Config:
    """Полная конфигурация контейнера."""

    input_dir: Path = Path(DEFAULT_INPUT_DIR)
    output_dir: Path = Path(DEFAULT_OUTPUT_DIR)
    hf_token: str = ""
    whisper_model: str = "medium"
    language: str = "auto"
    device: str = "cpu"
    compute_type: str = "int8"
    beam_size: int = 5
    output_formats: tuple[str, ...] = ("txt",)
    audio_extensions: tuple[str, ...] = DEFAULT_AUDIO_EXTENSIONS
    speaker_names: SpeakerNames = field(default_factory=SpeakerNames)
    num_speakers: int | None = None
    min_speakers: int | None = None
    max_speakers: int | None = None
    pause_gap: float = 1.0
    max_phrase_duration: float = 30.0
    watch_interval: float = 0.0
    diarization_model: str = DEFAULT_DIARIZATION_MODEL
    smooth_boundaries: bool = True
    vad_filter: bool = True


def load_config(env: Mapping[str, str] | None = None) -> Config:
    """Читает и валидирует конфигурацию из окружения."""
    env = os.environ if env is None else env

    by_label, ordered = parse_speaker_names(_value(env, "SPEAKER_NAMES", ""))
    prefix = _value(env, "SPEAKER_PREFIX", "Персонаж")

    language = _value(env, "LANGUAGE", "auto").lower()
    if language != "auto" and (not language.isalpha() or not 1 <= len(language) <= 5):
        raise ConfigError(
            f"LANGUAGE должен быть 'auto' или кодом языка (например, 'en' или 'de'), "
            f"получено: {language!r}"
        )

    device = _choice(env, "DEVICE", ("cpu", "cuda"), "cpu")
    default_compute = "int8" if device == "cpu" else "float16"

    return Config(
        input_dir=Path(_value(env, "INPUT_DIR", DEFAULT_INPUT_DIR)).expanduser(),
        output_dir=Path(_value(env, "OUTPUT_DIR", DEFAULT_OUTPUT_DIR)).expanduser(),
        hf_token=_value(env, "HF_TOKEN", ""),
        whisper_model=_value(env, "WHISPER_MODEL", "medium"),
        language=language,
        device=device,
        compute_type=_choice(env, "COMPUTE_TYPE", VALID_COMPUTE_TYPES, default_compute),
        beam_size=_int(env, "BEAM_SIZE", 5, minimum=1),  # type: ignore[arg-type]
        output_formats=_output_formats(env),
        audio_extensions=_audio_extensions(env),
        speaker_names=SpeakerNames(by_label=by_label, ordered=ordered, prefix=prefix),
        num_speakers=_int(env, "NUM_SPEAKERS", None, minimum=1),
        min_speakers=_int(env, "MIN_SPEAKERS", None, minimum=1),
        max_speakers=_int(env, "MAX_SPEAKERS", None, minimum=1),
        pause_gap=_float(env, "PAUSE_GAP", 1.0, minimum=0.05),
        max_phrase_duration=_float(env, "MAX_PHRASE_DURATION", 30.0, minimum=1.0),
        watch_interval=_float(env, "WATCH_INTERVAL", 0.0, minimum=0.0),
        diarization_model=_value(env, "DIARIZATION_MODEL", DEFAULT_DIARIZATION_MODEL),
        smooth_boundaries=_bool(env, "SMOOTH_BOUNDARIES"),
        vad_filter=_bool(env, "VAD_FILTER"),
    )