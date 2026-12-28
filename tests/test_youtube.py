"""Тесты модуля скачивания аудио с YouTube (yt-dlp заменяется заглушкой)."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from app import youtube


class TestIsYoutubeUrl:
    @pytest.mark.parametrize(
        "url",
        [
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            "http://youtube.com/watch?v=abc",
            "https://youtu.be/dQw4w9WgXcQ",
            "https://m.youtube.com/watch?v=abc",
            "https://music.youtube.com/watch?v=abc",
            "https://www.youtube.com/shorts/abc123",
            "https://www.youtube-nocookie.com/embed/abc",
        ],
    )
    def test_valid_urls(self, url: str):
        assert youtube.is_youtube_url(url)

    @pytest.mark.parametrize(
        "url",
        [
            "",
            "   ",
            "просто текст",
            "https://vimeo.com/12345",
            "https://notyoutube.com/watch?v=abc",
            "https://youtube.com.evil.example/watch?v=abc",
            "ftp://youtube.com/video",
        ],
    )
    def test_invalid_urls(self, url: str):
        assert not youtube.is_youtube_url(url)


class TestBuildDownloadCommand:
    def test_audio_only_mp3_flags(self):
        command = youtube.build_download_command("https://youtu.be/x", "/tmp/%(title)s.%(ext)s")
        assert command[0] == "yt-dlp"
        assert "--no-playlist" in command
        assert "-x" in command
        assert command[command.index("--audio-format") + 1] == "mp3"
        assert command[command.index("-o") + 1] == "/tmp/%(title)s.%(ext)s"
        assert command[-1] == "https://youtu.be/x"


class TestDownloadAudio:
    def test_moves_produced_mp3_to_output_dir(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        commands: list[list[str]] = []

        def fake_run(command):
            commands.append(command)
            template = command[command.index("-o") + 1]
            produced = Path(
                template.replace("%(title)s", "My Video").replace("%(ext)s", "mp3")
            )
            produced.write_bytes(b"ID3fake")
            return SimpleNamespace(returncode=0)

        monkeypatch.setattr(youtube.subprocess, "run", fake_run)

        out_dir = tmp_path / "output"
        result = youtube.download_audio("https://youtu.be/x", out_dir)

        assert result == out_dir / "My Video.mp3"
        assert result.read_bytes() == b"ID3fake"
        # временный каталог yt-dlp очищен после переноса
        template_dir = Path(commands[0][commands[0].index("-o") + 1]).parent
        assert not template_dir.exists()

    def test_fails_on_nonzero_returncode(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(
            youtube.subprocess, "run", lambda command: SimpleNamespace(returncode=1)
        )
        with pytest.raises(RuntimeError, match="yt-dlp"):
            youtube.download_audio("https://youtu.be/x", tmp_path / "output")

    def test_fails_when_no_mp3_produced(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(
            youtube.subprocess, "run", lambda command: SimpleNamespace(returncode=0)
        )
        with pytest.raises(RuntimeError, match="MP3"):
            youtube.download_audio("https://youtu.be/x", tmp_path / "output")