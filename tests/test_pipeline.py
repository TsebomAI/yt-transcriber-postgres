"""Интеграционные тесты оркестрации (тяжёлые зависимости заменены заглушками)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from app import main as app_main
from app.alignment import Word
from app.config import Config, SpeakerNames

URL = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"


class TestProcessFile:
    def test_end_to_end_with_stubs(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        input_dir = tmp_path / "input"
        input_dir.mkdir()
        audio = input_dir / "talk.mp3"
        audio.write_bytes(b"fake mp3")
        output_dir = tmp_path / "output"

        turns = [(0.0, 2.0, "SPEAKER_00"), (2.5, 5.0, "SPEAKER_01")]
        words = [
            Word(0.2, 0.8, "Hello"),
            Word(1.0, 1.8, "there."),
            Word(3.0, 3.5, "Hallo"),
            Word(3.6, 4.5, "Welt."),
        ]

        monkeypatch.setattr(app_main, "convert_to_wav", lambda src, dst: dst.write_bytes(b"RIFF"))
        monkeypatch.setattr(app_main, "diarize", lambda wav, pipeline, cfg: turns)
        monkeypatch.setattr(app_main, "transcribe_words", lambda model, path, cfg: words)

        config = Config(
            input_dir=input_dir,
            output_dir=output_dir,
            output_formats=("txt", "json"),
            speaker_names=SpeakerNames(ordered=("Анна",)),
        )
        outputs = app_main.process_file(audio, config, None, None)

        assert outputs == [output_dir / "talk.txt", output_dir / "talk.json"]

        txt = (output_dir / "talk.txt").read_text(encoding="utf-8")
        assert "[00:00:00.200 --> 00:00:01.800] Анна: Hello there." in txt
        assert "[00:00:03.000 --> 00:00:04.500] Персонаж 2: Hallo Welt." in txt

        payload = json.loads((output_dir / "talk.json").read_text(encoding="utf-8"))
        assert len(payload["phrases"]) == 2
        assert payload["phrases"][0]["speaker"] == "Анна"


class TestPromptUrl:
    def test_strips_and_returns_url(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr("builtins.input", lambda prompt="": "  https://youtu.be/x  ")
        assert app_main.prompt_url() == "https://youtu.be/x"

    def test_reprompts_on_empty_answer(self, monkeypatch: pytest.MonkeyPatch):
        answers = iter(["", "https://youtu.be/x"])
        monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
        assert app_main.prompt_url() == "https://youtu.be/x"


@pytest.fixture
def stubs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict:
    """Заглушки моделей, загрузки и обработки: main проходит весь путь без yt-dlp и ML."""
    output_dir = tmp_path / "output"
    monkeypatch.setenv("OUTPUT_DIR", str(output_dir))
    monkeypatch.setenv("HF_TOKEN", "hf-test")
    monkeypatch.delenv("YOUTUBE_URL", raising=False)

    calls: dict = {}

    monkeypatch.setattr(app_main, "load_pipeline", lambda config: object())
    monkeypatch.setattr(app_main, "load_model", lambda config: object())

    def fake_download(url, out_dir):
        calls["url"] = url
        calls["out_dir"] = out_dir
        mp3 = out_dir / "Test Video.mp3"
        mp3.write_bytes(b"ID3fake")
        return mp3

    def fake_process(audio_path, config, whisper_model, pipeline):
        calls["audio"] = audio_path
        txt = config.output_dir / f"{audio_path.stem}.txt"
        txt.write_text("stub", encoding="utf-8")
        calls["txt"] = txt
        return [txt]

    monkeypatch.setattr(app_main, "download_audio", fake_download)
    monkeypatch.setattr(app_main, "process_file", fake_process)
    return calls


class TestMain:
    def test_url_from_argument_produces_mp3_and_txt(self, stubs: dict):
        assert app_main.main([URL]) == 0
        assert stubs["url"] == URL
        # результат — пара файлов с одинаковым именем: <название>.mp3 и <название>.txt
        mp3, txt = stubs["audio"], stubs["txt"]
        assert mp3.suffix == ".mp3"
        assert txt.suffix == ".txt"
        assert mp3.stem == txt.stem
        assert mp3.parent == stubs["out_dir"] == txt.parent

    def test_url_from_interactive_prompt(self, stubs: dict, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr("builtins.input", lambda prompt="": URL)
        assert app_main.main([]) == 0
        assert stubs["url"] == URL

    def test_invalid_url_rejected_before_download(self, stubs: dict, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr("builtins.input", lambda prompt="": "просто текст")
        assert app_main.main([]) == 2
        assert "url" not in stubs  # скачивание не запускалось

    def test_no_url_on_eof(self, monkeypatch: pytest.MonkeyPatch):
        def raiser(prompt=""):
            raise EOFError

        monkeypatch.setattr("builtins.input", raiser)
        assert app_main.main([]) == 2

    def test_missing_token_fails_before_download(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        # без HF_TOKEN программа обязана выйти с понятной ошибкой (код 2),
        # не скачивая видео и не импортируя pyannote (реальный load_pipeline
        # проверяет токен до тяжёлого импорта)
        monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "output"))
        monkeypatch.setenv("HF_TOKEN", "")

        def forbidden_download(url, out_dir):
            raise AssertionError("скачивание не должно запускаться без HF_TOKEN")

        monkeypatch.setattr(app_main, "download_audio", forbidden_download)
        assert app_main.main([URL]) == 2

    def test_download_failure_returns_1(self, stubs: dict, monkeypatch: pytest.MonkeyPatch):
        def failing_download(url, out_dir):
            raise RuntimeError("yt-dlp не смог скачать аудио")

        monkeypatch.setattr(app_main, "download_audio", failing_download)
        assert app_main.main([URL]) == 1

    def test_bad_config_returns_2(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv("NUM_SPEAKERS", "много")
        monkeypatch.setenv("HF_TOKEN", "hf-test")
        assert app_main.main([URL]) == 2