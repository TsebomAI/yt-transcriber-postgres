"""Чистая логика: распределение слов по спикерам и сборка фраз.

Модуль не зависит от внешних библиотек (только stdlib) и покрыт тестами.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

from .config import SpeakerNames

# Ребро диаризации: (начало, конец, метка спикера)
Turn = tuple[float, float, str]

# Знаки конца предложения, после которых фраза считается завершённой
SENTENCE_ENDINGS = frozenset(".!?…")

# Символы, которые могут стоять после знака конца предложения («текст.» » ")
TRAILING_CHARS = frozenset("\"'»)]}")

# Символы, после которых следующий токен не отделяется пробелом
NO_SPACE_AFTER = frozenset("([{«„")

# Символы, перед которыми токен не отделяется пробелом
NO_SPACE_BEFORE = frozenset(")]},.;:!?…%»'`")


@dataclass(frozen=True)
class Word:
    """Одно слово с таймкодами (как в word_timestamps у Whisper)."""

    start: float
    end: float
    text: str
    speaker: str | None = None


@dataclass(frozen=True)
class Phrase:
    """Готовая фраза: таймкоды, персонаж и текст."""

    start: float
    end: float
    speaker: str
    text: str


def overlap(start_a: float, end_a: float, start_b: float, end_b: float) -> float:
    """Длительность пересечения двух отрезков (0, если не пересекаются)."""
    return max(0.0, min(end_a, end_b) - max(start_a, start_b))


def assign_speaker(start: float, end: float, turns: list[Turn]) -> str | None:
    """Метка спикера для отрезка речи по пересечению с ребрами диаризации.

    Выбирается ребро с максимальным пересечением. Если пересечений нет,
    берётся ближайшее ребро (минимальный разрыв во времени). Если ребер
    нет вовсе — ``None``.
    """
    best_label: str | None = None
    best_overlap = 0.0
    for turn_start, turn_end, label in turns:
        current = overlap(start, end, turn_start, turn_end)
        if current > best_overlap:
            best_label, best_overlap = label, current
    if best_label is not None:
        return best_label

    # Фолбэк: ближайшее ребро по distance до отрезка слова
    best_label = None
    best_distance: float | None = None
    for turn_start, turn_end, label in turns:
        distance = max(turn_start - end, start - turn_end, 0.0)
        if best_distance is None or distance < best_distance:
            best_distance, best_label = distance, label
    return best_label


def assign_speakers(words: list[Word], turns: list[Turn]) -> list[Word]:
    """Проставляет спикера каждому слову (порядок сохраняется)."""
    return [
        replace(word, speaker=assign_speaker(word.start, word.end, turns))
        for word in words
    ]


# Граница диаризации может «отъесть» слово у соседнего спикера:
# «To the following questions…» — слово «To» попало предыдущему спикеру.
SMOOTH_MAX_GAP = 0.5  # макс. зазор до следующего слова, сек
SMOOTH_MIN_FOLLOW_WORDS = 2  # сколько слов должны продолжить следующий спикер…
SMOOTH_MIN_FOLLOW_DURATION = 1.5  # …или на какую длительность


def smooth_speaker_boundaries(
    words: list[Word],
    max_gap: float = SMOOTH_MAX_GAP,
    min_follow_words: int = SMOOTH_MIN_FOLLOW_WORDS,
    min_follow_duration: float = SMOOTH_MIN_FOLLOW_DURATION,
) -> list[Word]:
    """Возвращает «отъеденные» на границах слова их законному спикеру.

    Слово переназначается следующему спикеру, если:
      * оно не заканчивается знаком конца предложения (иначе пострадают
        короткие ответы «Yes.»/«No.»);
      * следующее слово принадлежит другому спикеру и это слово не
        разорвано паузой;
      * следующий спикер продолжает хотя бы ``min_follow_words`` слов
        или не меньше ``min_follow_duration`` секунд — то есть слово
        действительно было его началом, а не самостоятельной репликой.
    """
    if not words:
        return words

    speakers: list[str | None] = [word.speaker for word in words]

    for _ in range(len(words) + 1):  # итерации до стабилизации (с запасом)
        changed = False
        for i in range(len(words) - 1):
            current = speakers[i]
            nxt = speakers[i + 1]
            if current is None or nxt is None or nxt == current:
                continue
            if ends_sentence(words[i].text):
                continue
            gap = words[i + 1].start - words[i].end
            if gap > max_gap:
                continue

            # продолжает ли следующий спикер свою речь?
            follow_words = 0
            j = i + 1
            while j < len(words) and speakers[j] == nxt:
                follow_words += 1
                j += 1
            follow_duration = 0.0
            if follow_words:
                follow_duration = words[j - 1].end - words[i + 1].start

            if (
                follow_words >= min_follow_words
                or follow_duration >= min_follow_duration
            ):
                speakers[i] = nxt
                changed = True

        if not changed:
            break

    return [replace(word, speaker=speakers[i]) for i, word in enumerate(words)]


def ends_sentence(text: str) -> bool:
    """Заканчивается ли текст признаком конца предложения («….» «…?» «…!»)."""
    stripped = text.strip()
    while stripped and stripped[-1] in TRAILING_CHARS:
        stripped = stripped[:-1]
    return bool(stripped) and stripped[-1] in SENTENCE_ENDINGS


def join_words(words: list[str]) -> str:
    """Склеивает слова в текст, корректно обрабатывая пунктуацию."""
    parts = [word.strip() for word in words if word.strip()]
    if not parts:
        return ""
    result = parts[0]
    for token in parts[1:]:
        if result[-1] in NO_SPACE_AFTER or token[0] in NO_SPACE_BEFORE:
            result += token
        else:
            result += f" {token}"
    return result


def build_phrases(
    words: list[Word],
    pause_gap: float = 1.0,
    max_duration: float = 30.0,
) -> list[Phrase]:
    """Собирает фразы из слов с таймкодами и спикерами.

    Фраза завершается при:
      * смене спикера;
      * паузе дольше ``pause_gap`` секунд;
      * знак конца предложения после слова;
      * превышении ``max_duration`` секунд.
    """
    usable = sorted(
        (word for word in words if word.text.strip()),
        key=lambda word: (word.start, word.end),
    )

    phrases: list[Phrase] = []
    current: list[Word] = []

    def flush() -> None:
        if not current:
            return
        phrases.append(
            Phrase(
                start=current[0].start,
                end=current[-1].end,
                speaker=current[0].speaker or "",
                text=join_words([word.text for word in current]),
            )
        )
        current.clear()

    for word in usable:
        if current and word.speaker != current[0].speaker:
            flush()
        if current:
            pause = word.start - current[-1].end
            if pause > pause_gap:
                flush()
            elif word.end - current[0].start > max_duration:
                flush()
        current.append(word)
        if ends_sentence(word.text):
            flush()

    flush()
    return phrases


def apply_speaker_names(phrases: list[Phrase], names: SpeakerNames) -> list[Phrase]:
    """Заменяет метки диаризации на имена персонажей.

    Порядок персонажей определяется их первым появлением в записи.
    """
    appearance: dict[str, int] = {}
    result: list[Phrase] = []
    for phrase in phrases:
        if phrase.speaker not in appearance:
            appearance[phrase.speaker] = len(appearance)
        result.append(
            replace(
                phrase,
                speaker=names.display_name(phrase.speaker, appearance[phrase.speaker]),
            )
        )
    return result