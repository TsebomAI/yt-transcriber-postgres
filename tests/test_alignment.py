"""Тесты распределения спикеров и сборки фраз."""
from __future__ import annotations

from app.alignment import (
    Word,
    assign_speaker,
    assign_speakers,
    build_phrases,
    ends_sentence,
    join_words,
    apply_speaker_names,
    smooth_speaker_boundaries,
)
from app.config import SpeakerNames


class TestAssignSpeaker:
    def test_uses_overlapping_turn(self):
        turns = [(0.0, 2.0, "SPEAKER_00"), (2.5, 4.0, "SPEAKER_01")]
        # слово пересекает оба ребра, но больше — со вторым
        assert assign_speaker(2.2, 2.8, turns) == "SPEAKER_01"
        # слово внутри первого ребра
        assert assign_speaker(0.5, 1.0, turns) == "SPEAKER_00"

    def test_falls_back_to_closest_turn(self):
        turns = [(0.0, 1.0, "SPEAKER_00"), (3.0, 4.0, "SPEAKER_01")]
        # нет пересечений: ближе к SPEAKER_00 (разрыв 0.5 против 1.2)
        assert assign_speaker(1.5, 1.8, turns) == "SPEAKER_00"
        # ближе к SPEAKER_01 (разрыв 0.2)
        assert assign_speaker(2.6, 2.8, turns) == "SPEAKER_01"

    def test_empty_turns(self):
        assert assign_speaker(1.0, 2.0, []) is None

    def test_assign_speakers_keeps_order(self):
        turns = [(0.0, 1.0, "A"), (1.0, 2.0, "B")]
        words = [Word(0.1, 0.5, "привет"), Word(1.1, 1.5, "пока")]
        result = assign_speakers(words, turns)
        assert [word.speaker for word in result] == ["A", "B"]
        assert [word.text for word in result] == ["привет", "пока"]


class TestEndsSentence:
    def test_sentence_endings(self):
        assert ends_sentence("stop.")
        assert ends_sentence("why?")
        assert ends_sentence("go!")
        assert ends_sentence("wait…")

    def test_trailing_quotes(self):
        assert ends_sentence('«ушёл он.»')
        assert ends_sentence('said he."')

    def test_not_sentence(self):
        assert not ends_sentence("continue")
        assert not ends_sentence("5.5")
        assert not ends_sentence("")


class TestJoinWords:
    def test_basic(self):
        assert join_words([" Hello ", "world"]) == "Hello world"

    def test_punctuation_no_extra_space(self):
        assert join_words(["Hello,", "world"]) == "Hello, world"
        assert join_words(["Wait", "?"]) == "Wait?"
        assert join_words(["(as", "ide)"]) == "(as ide)"
        assert join_words(['«привет,', "—", "сказал", "он»"]) == "«привет, — сказал он»"

    def test_empty(self):
        assert join_words([]) == ""
        assert join_words(["  ", ""]) == ""


class TestBuildPhrases:
    @staticmethod
    def _word(start, end, text, speaker="SPEAKER_00"):
        return Word(start, end, text, speaker)

    def test_single_phrase(self):
        words = [self._word(0.0, 1.0, "Hello"), self._word(1.0, 2.0, "world")]
        phrases = build_phrases(words)
        assert len(phrases) == 1
        assert phrases[0].text == "Hello world"
        assert (phrases[0].start, phrases[0].end) == (0.0, 2.0)
        assert phrases[0].speaker == "SPEAKER_00"

    def test_splits_on_speaker_change(self):
        words = [
            self._word(0.0, 1.0, "Алло.", "A"),
            self._word(1.0, 2.0, "Здравствуйте!", "B"),
        ]
        phrases = build_phrases(words)
        assert len(phrases) == 2
        assert [phrase.speaker for phrase in phrases] == ["A", "B"]

    def test_splits_on_long_pause(self):
        words = [
            self._word(0.0, 1.0, "Начало"),
            self._word(5.0, 6.0, "конец"),  # пауза 4 c > 1 c по умолчанию
        ]
        phrases = build_phrases(words)
        assert len(phrases) == 2
        assert phrases[0].text == "Начало"
        assert phrases[1].text == "конец"

    def test_pause_threshold_is_configurable(self):
        words = [
            self._word(0.0, 1.0, "Раз"),
            self._word(2.0, 3.0, "два"),  # пауза 1 c
        ]
        assert len(build_phrases(words, pause_gap=0.5)) == 2
        assert len(build_phrases(words, pause_gap=2.0)) == 1

    def test_splits_on_sentence_end(self):
        words = [
            self._word(0.0, 1.0, "Привет."),
            self._word(1.0, 2.0, "Как дела?"),
        ]
        phrases = build_phrases(words)
        assert len(phrases) == 2

    def test_splits_on_max_duration(self):
        words = [
            self._word(0.0, 10.0, "слово"),
            self._word(10.0, 20.0, "слово"),
            self._word(20.0, 31.0, "слово"),  # превышение 30 c
        ]
        phrases = build_phrases(words, max_duration=30.0)
        assert len(phrases) == 2
        assert phrases[0].end == 20.0
        assert phrases[1].start == 20.0

    def test_skips_empty_words(self):
        words = [self._word(0.0, 1.0, "  "), self._word(1.0, 2.0, "ok")]
        phrases = build_phrases(words)
        assert len(phrases) == 1
        assert phrases[0].text == "ok"

    def test_no_speaker_becomes_empty_label(self):
        words = [Word(0.0, 1.0, "тишина", None)]
        phrases = build_phrases(words)
        assert phrases[0].speaker == ""


class TestSmoothSpeakerBoundaries:
    @staticmethod
    def _w(start, end, text, speaker):
        return Word(start, end, text, speaker)

    def test_reclaims_stolen_boundary_word(self):
        # «To» утащено предыдущим спикером, но начинается фразой другого
        words = [
            self._w(0.0, 1.0, "I", "B"),
            self._w(1.0, 1.4, "give", "B"),
            self._w(1.4, 1.9, "information.", "B"),
            self._w(1.9, 2.0, "To", "B"),  # <- должно стать A
            self._w(2.0, 2.3, "the", "A"),
            self._w(2.3, 3.0, "following", "A"),
            self._w(3.0, 4.0, "questions,", "A"),
            self._w(4.0, 5.0, "the", "A"),
            self._w(5.0, 5.5, "answer", "A"),
            self._w(5.5, 5.8, "is", "A"),
            self._w(5.8, 6.0, "yes", "A"),
            self._w(6.0, 6.3, "or", "A"),
            self._w(6.3, 6.6, "no.", "A"),
        ]
        result = smooth_speaker_boundaries(words)
        assert [word.speaker for word in result][3] == "A"
        # остальные слова не тронуты
        assert [word.speaker for word in result][:3] == ["B", "B", "B"]

    def test_short_answers_are_protected(self):
        # «Yes.» заканчивается точкой — не должно быть переназначено
        words = [
            self._w(0.0, 1.0, "Do", "A"),
            self._w(1.0, 1.5, "you", "A"),
            self._w(1.5, 2.0, "understand?", "A"),
            self._w(2.5, 3.0, "Yes.", "B"),
            self._w(3.5, 4.0, "Does", "A"),
            self._w(4.0, 4.5, "Richie", "A"),
            self._w(4.5, 5.0, "trust", "A"),
            self._w(5.0, 5.5, "you?", "A"),
        ]
        result = smooth_speaker_boundaries(words)
        assert result[3].speaker == "B"

    def test_isolated_word_without_continuation_stays(self):
        # следующий спикер не продолжает — слово остаётся своим
        words = [
            self._w(0.0, 1.0, "hello", "A"),
            self._w(1.0, 1.3, "In", "B"),
            self._w(1.4, 1.7, "ok", "A"),  # A продолжает всего одно короткое слово
        ]
        result = smooth_speaker_boundaries(words)
        assert result[1].speaker == "B"

    def test_island_between_speakers_is_merged(self):
        # одиночное слово между двумя спикерами с продолжением
        words = [
            self._w(0.0, 1.0, "a", "A"),
            self._w(1.0, 1.3, "In", "B"),
            self._w(1.4, 2.0, "b", "A"),
            self._w(2.0, 3.0, "c", "A"),
            self._w(3.0, 4.0, "d", "A"),
        ]
        result = smooth_speaker_boundaries(words)
        assert [word.speaker for word in result] == ["A", "A", "A", "A", "A"]

    def test_pause_before_does_not_block_reclaim(self):
        # Реальная ситуация (MobLand): после вопроса «Does Richie trust you?»
        # пауза ~2.6 c, затем тот же спикер продолжает «In Richie's... is
        # yes or no?» — слово «In» должно вернуться ему, несмотря на паузу
        # перед ним.
        words = [
            self._w(0.0, 1.5, "Does", "A"),
            self._w(1.5, 2.0, "Richie", "A"),
            self._w(2.0, 2.5, "trust", "A"),
            self._w(2.5, 3.0, "you?", "A"),
            self._w(5.6, 5.9, "In", "B"),  # пауза 2.6 c перед словом
            self._w(5.9, 6.3, "Richie's...", "A"),
            self._w(6.3, 6.6, "is", "A"),
            self._w(6.6, 7.0, "yes", "A"),
            self._w(7.0, 7.3, "or", "A"),
            self._w(7.3, 7.6, "no?", "A"),
        ]
        result = smooth_speaker_boundaries(words)
        assert result[4].speaker == "A"

    def test_empty_list(self):
        assert smooth_speaker_boundaries([]) == []


class TestApplySpeakerNames:
    def test_first_appearance_order(self):
        from app.alignment import Phrase

        phrases = [
            Phrase(0.0, 1.0, "SPEAKER_01", "реплика"),
            Phrase(1.0, 2.0, "SPEAKER_00", "реплика"),
            Phrase(2.0, 3.0, "SPEAKER_01", "реплика"),
        ]
        names = SpeakerNames(ordered=("Анна", "Борис"), prefix="Персонаж")
        result = apply_speaker_names(phrases, names)
        # порядок определяется первым появлением: SPEAKER_01 -> Анна
        assert [phrase.speaker for phrase in result] == ["Анна", "Борис", "Анна"]

    def test_mapping_renames_only_known_speakers(self):
        from app.alignment import Phrase

        phrases = [
            Phrase(0.0, 1.0, "SPEAKER_00", "реплика"),
            Phrase(1.0, 2.0, "SPEAKER_01", "реплика"),
        ]
        names = SpeakerNames(by_label={"SPEAKER_01": "Клавдий"}, prefix="Персонаж")
        result = apply_speaker_names(phrases, names)
        assert result[0].speaker == "Персонаж 1"
        assert result[1].speaker == "Клавдий"