"""Тесты загрузки аудио в память для pyannote (без torchcodec)."""
from __future__ import annotations

import struct
import sys
import types
import wave
from pathlib import Path

import numpy as np
import pytest

from app import diarize as diarize_mod
from app.config import Config


def make_wav(path: Path, samples: list[int], rate: int = 16000) -> None:
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(rate)
        wav_file.writeframes(struct.pack(f"<{len(samples)}h", *samples))


@pytest.fixture
def fake_torch(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    """Подменяет torch заглушкой (в тестах нет ML-зависимостей)."""

    class FakeTensor:
        def __init__(self, array: np.ndarray):
            self._array = array
            self.shape = (1, len(array))

        def unsqueeze(self, dim: int) -> "FakeTensor":
            assert dim == 0
            return self

    module = types.ModuleType("torch")
    module.from_numpy = lambda array: FakeTensor(np.asarray(array))
    monkeypatch.setitem(sys.modules, "torch", module)
    return module


class TestLoadWaveform:
    def test_returns_waveform_dict(self, fake_torch, tmp_path: Path):
        wav = tmp_path / "clip.wav"
        make_wav(wav, [0, 16384, -16384, 32767])

        payload = diarize_mod._load_waveform(wav)

        assert payload["sample_rate"] == 16000
        assert payload["uri"] == "clip"
        assert payload["waveform"].shape == (1, 4)
        values = payload["waveform"]._array
        assert values[0] == 0.0
        assert values[1] == pytest.approx(0.5, abs=1e-3)
        assert values[2] == pytest.approx(-0.5, abs=1e-3)
        assert values[3] == pytest.approx(1.0, abs=1e-3)

    def test_rejects_unexpected_bit_depth(self, fake_torch, tmp_path: Path):
        wav = tmp_path / "clip.wav"
        with wave.open(str(wav), "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(1)
            wav_file.setframerate(16000)
            wav_file.writeframes(b"\x00\x00")

        with pytest.raises(RuntimeError, match="разрядность"):
            diarize_mod._load_waveform(wav)


class _FakeSegment:
    """Сегмент в формате API pyannote 4.x (атрибуты segment/speaker)."""

    def __init__(self, start: float, end: float, speaker: str):
        self.segment = types.SimpleNamespace(start=start, end=end)
        self.speaker = speaker


class TestDiarize:
    def test_passes_waveform_dict_not_path(self, tmp_path: Path, monkeypatch):
        wav = tmp_path / "clip.wav"
        make_wav(wav, [0, 1000, -1000, 2000])

        captured: dict = {}

        class FakePipeline:
            def __call__(self, file, **kwargs):
                captured["file"] = file
                captured["kwargs"] = kwargs
                return [
                    _FakeSegment(0.0, 1.0, "SPEAKER_00"),
                    _FakeSegment(1.0, 2.5, "SPEAKER_01"),
                ]

        payload = {"waveform": "FAKE", "sample_rate": 16000}
        monkeypatch.setattr(diarize_mod, "_load_waveform", lambda path: payload)

        turns = diarize_mod.diarize(wav, FakePipeline(), Config(num_speakers=2))

        assert captured["file"] is payload
        assert captured["kwargs"] == {"num_speakers": 2}
        assert turns == [(0.0, 1.0, "SPEAKER_00"), (1.0, 2.5, "SPEAKER_01")]

    def test_retries_without_kwargs_on_type_error(self, tmp_path: Path, monkeypatch):
        wav = tmp_path / "clip.wav"
        make_wav(wav, [0, 1000])

        calls: list[int] = []

        class FakePipeline:
            def __call__(self, file, **kwargs):
                calls.append(len(kwargs))
                if kwargs:
                    raise TypeError("unexpected keyword argument")
                return [_FakeSegment(0.0, 1.0, "SPEAKER_00")]

        monkeypatch.setattr(
            diarize_mod, "_load_waveform", lambda path: {"waveform": None, "sample_rate": 16000}
        )

        turns = diarize_mod.diarize(wav, FakePipeline(), Config(min_speakers=1))

        assert calls == [1, 0]
        assert turns == [(0.0, 1.0, "SPEAKER_00")]