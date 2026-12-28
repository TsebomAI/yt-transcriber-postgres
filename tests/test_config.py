"""Тесты конфигурации."""
from __future__ import annotations

from pathlib import Path

import pytest

from app.config import (
    DEFAULT_AUDIO_EXTENSIONS,
    ConfigError,
    SpeakerNames,
    load_config,
    parse_speaker_names,
)


class TestDefaults:
    def test_defaults(self):
        config = load_config({})
        assert config.input_dir == Path("/data/input")
        assert config.output_dir == Path("/data/output")
        assert config.whisper_model == "medium"
        assert config.language == "auto"
        assert config.device == "cpu"
        assert config.compute_type == "int8"
        assert config.output_formats == ("txt",)
        assert config.audio_extensions == DEFAULT_AUDIO_EXTENSIONS
        assert config.speaker_names.prefix == "Персонаж"
        assert config.speaker_names.ordered == ()
        assert config.speaker_names.by_label == {}
        assert config.pause_gap == 1.0
        assert config.max_phrase_duration == 30.0
        assert config.watch_interval == 0.0
        assert config.smooth_boundaries is True
        assert config.vad_filter is True

    def test_defaults_cuda_device_changes_compute_type(self):
        config = load_config({"DEVICE": "cuda"})
        assert config.device == "cuda"
        assert config.compute_type == "float16"


class TestEnvOverrides:
    def test_basic_overrides(self):
        config = load_config(
            {
                "INPUT_DIR": "~/audio",
                "OUTPUT_DIR": "/tmp/out",
                "HF_TOKEN": "hf_test",
                "WHISPER_MODEL": "base",
                "LANGUAGE": "de",
                "DEVICE": "cpu",
                "COMPUTE_TYPE": "float32",
            }
        )
        assert config.hf_token == "hf_test"
        assert config.whisper_model == "base"
        assert config.language == "de"
        assert config.compute_type == "float32"
        assert config.input_dir == Path.home() / "audio"
        assert config.output_dir == Path("/tmp/out")

    def test_output_formats(self):
        config = load_config({"OUTPUT_FORMATS": "txt,srt,json"})
        assert config.output_formats == ("txt", "srt", "json")

    def test_output_formats_deduplicated(self):
        config = load_config({"OUTPUT_FORMATS": "txt,txt,srt"})
        assert config.output_formats == ("txt", "srt")

    def test_output_formats_unknown_raises(self):
        with pytest.raises(ConfigError, match="Неизвестные форматы"):
            load_config({"OUTPUT_FORMATS": "txt,xml"})

    def test_speaker_names_ordered(self):
        config = load_config({"SPEAKER_NAMES": "Гамлет,Клавдий"})
        assert config.speaker_names.ordered == ("Гамлет", "Клавдий")
        assert config.speaker_names.by_label == {}

    def test_speaker_names_mapping(self):
        config = load_config(
            {"SPEAKER_NAMES": "SPEAKER_00=Гамлет; SPEAKER_01 = Клавдий "}
        )
        assert config.speaker_names.by_label == {
            "SPEAKER_00": "Гамлет",
            "SPEAKER_01": "Клавдий",
        }
        assert config.speaker_names.ordered == ()

    def test_speaker_names_bad_mapping_raises(self):
        with pytest.raises(ConfigError):
            parse_speaker_names("Гамлет=;Клавдий")

    def test_speaker_prefix(self):
        config = load_config({"SPEAKER_PREFIX": "Голос"})
        assert config.speaker_names.prefix == "Голос"

    def test_diarization_hints(self):
        config = load_config(
            {"NUM_SPEAKERS": "3", "MIN_SPEAKERS": "1", "MAX_SPEAKERS": "5"}
        )
        assert config.num_speakers == 3
        assert config.min_speakers == 1
        assert config.max_speakers == 5

    def test_watch_interval(self):
        assert load_config({"WATCH_INTERVAL": "30"}).watch_interval == 30.0

    def test_bool_overrides(self):
        assert load_config({"SMOOTH_BOUNDARIES": "0"}).smooth_boundaries is False
        assert load_config({"VAD_FILTER": "false"}).vad_filter is False
        assert load_config({"SMOOTH_BOUNDARIES": "1"}).smooth_boundaries is True
        assert load_config({"VAD_FILTER": ""}).vad_filter is True

    def test_audio_extensions(self):
        config = load_config({"AUDIO_EXTENSIONS": "mp3,wav"})
        assert config.audio_extensions == (".mp3", ".wav")

    def test_numeric_validation(self):
        with pytest.raises(ConfigError):
            load_config({"NUM_SPEAKERS": "abc"})
        with pytest.raises(ConfigError):
            load_config({"NUM_SPEAKERS": "0"})
        with pytest.raises(ConfigError):
            load_config({"PAUSE_GAP": "-1"})
        with pytest.raises(ConfigError):
            load_config({"MAX_PHRASE_DURATION": "0.5"})
        with pytest.raises(ConfigError):
            load_config({"WATCH_INTERVAL": "-5"})

    def test_invalid_choices(self):
        with pytest.raises(ConfigError):
            load_config({"DEVICE": "tpu"})
        with pytest.raises(ConfigError):
            load_config({"COMPUTE_TYPE": "magic"})
        with pytest.raises(ConfigError):
            load_config({"LANGUAGE": "123"})


class TestSpeakerNames:
    def test_display_name_prefers_mapping(self):
        names = SpeakerNames(
            by_label={"SPEAKER_01": "Клавдий"},
            ordered=("Гамлет",),
            prefix="Персонаж",
        )
        assert names.display_name("SPEAKER_01", 0) == "Клавдий"
        assert names.display_name("SPEAKER_00", 0) == "Гамлет"
        assert names.display_name("SPEAKER_07", 4) == "Персонаж 5"

    def test_display_name_falls_back_to_prefix(self):
        names = SpeakerNames(prefix="Voice")
        assert names.display_name("SPEAKER_03", 9) == "Voice 10"