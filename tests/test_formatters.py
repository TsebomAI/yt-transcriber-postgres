"""Тесты форматтеров вывода."""
from __future__ import annotations

import json

from app.alignment import Phrase
from app.formatters import (
    format_json,
    format_srt,
    format_timestamp,
    format_timestamp_srt,
    format_txt,
    format_vtt,
)

PHRASES = [
    Phrase(0.5, 3.25, "Гамлет", "Быть или не быть?"),
    Phrase(3.25, 10.0, "Клавдий", "Вот в чём вопрос."),
]


class TestTimestamps:
    def test_zero(self):
        assert format_timestamp(0) == "00:00:00.000"

    def test_milliseconds(self):
        assert format_timestamp(3661.5) == "01:01:01.500"

    def test_rounding(self):
        assert format_timestamp(1.9999) == "00:00:02.000"

    def test_negative_clamped(self):
        assert format_timestamp(-5) == "00:00:00.000"

    def test_srt_uses_comma(self):
        assert format_timestamp_srt(65.25) == "00:01:05,250"


class TestTxt:
    def test_contains_time_range_and_speaker(self):
        text = format_txt(PHRASES)
        assert "[00:00:00.500 --> 00:00:03.250] Гамлет: Быть или не быть?" in text
        assert "[00:00:03.250 --> 00:00:10.000] Клавдий: Вот в чём вопрос." in text

    def test_two_lines(self):
        assert len(format_txt(PHRASES).strip().splitlines()) == 2

    def test_header(self):
        text = format_txt(PHRASES, header="file.mp3")
        assert text.startswith("file.mp3\n\n")

    def test_without_header(self):
        assert not format_txt(PHRASES).startswith("\n")

    def test_empty(self):
        assert format_txt([]) == "\n"


class TestSrt:
    def test_uses_comma_separator(self):
        srt = format_srt(PHRASES)
        assert "00:00:00,500 --> 00:00:03,250" in srt

    def test_numbered_blocks(self):
        srt = format_srt(PHRASES)
        assert srt.startswith("1\n")
        assert "\n2\n" in srt

    def test_body_contains_speaker(self):
        assert "Гамлет: Быть или не быть?" in format_srt(PHRASES)


class TestVtt:
    def test_header(self):
        assert format_vtt(PHRASES).startswith("WEBVTT\n\n")

    def test_uses_dot_separator(self):
        assert "00:00:00.500 --> 00:00:03.250" in format_vtt(PHRASES)


class TestJson:
    def test_is_valid(self):
        payload = json.loads(format_json(PHRASES, source="file.mp3", language="en"))
        assert payload["source"] == "file.mp3"
        assert payload["language"] == "en"
        assert len(payload["phrases"]) == 2

    def test_fields(self):
        payload = json.loads(format_json(PHRASES))
        first = payload["phrases"][0]
        assert first["start"] == 0.5
        assert first["end"] == 3.25
        assert first["start_text"] == "00:00:00.500"
        assert first["speaker"] == "Гамлет"
        assert first["text"] == "Быть или не быть?"

    def test_cyrillic_not_escaped(self):
        assert "Гамлет" in format_json(PHRASES)