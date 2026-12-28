"""Тесты поиска аудиофайлов и импортов приложения."""
from __future__ import annotations

from pathlib import Path

from app.audio import find_audio_files


def test_find_audio_files_filters_and_sorts(tmp_path: Path):
    (tmp_path / "b_track.mp3").write_bytes(b"x")
    (tmp_path / "A_TRACK.MP3").write_bytes(b"x")
    (tmp_path / "c_track.wav").write_bytes(b"x")
    (tmp_path / "notes.txt").write_text("not audio")
    (tmp_path / "sub").mkdir()

    files = find_audio_files(tmp_path, (".mp3", ".wav"))
    assert files == [tmp_path / "A_TRACK.MP3", tmp_path / "b_track.mp3", tmp_path / "c_track.wav"]


def test_find_audio_files_missing_dir(tmp_path: Path):
    import pytest

    with pytest.raises(FileNotFoundError):
        find_audio_files(tmp_path / "nope", (".mp3",))


def test_app_modules_importable_without_ml_deps():
    """Модули приложения должны импортироваться без torch/pyannote/faster-whisper."""
    import app.alignment  # noqa: F401
    import app.asr  # noqa: F401
    import app.audio  # noqa: F401
    import app.config  # noqa: F401
    import app.diarize  # noqa: F401
    import app.formatters  # noqa: F401
    import app.main  # noqa: F401