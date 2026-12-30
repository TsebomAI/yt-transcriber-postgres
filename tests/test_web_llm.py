"""Тесты лёгкой логики разбора фраз без обращения к внешнему API."""
from __future__ import annotations

from web.llm import _chat_completions_url, normalize_analysis, phrase_hash


class TestPhraseHash:
    def test_ignores_case_and_extra_whitespace(self):
        assert phrase_hash("  Look  Forward\tTO  ") == phrase_hash("look forward to")

    def test_different_text_has_different_hash(self):
        assert phrase_hash("look forward to") != phrase_hash("catch up with")


class TestChatCompletionsUrl:
    def test_appends_endpoint(self):
        assert _chat_completions_url("https://ai.wormsoft.ru/api/gpt") == (
            "https://ai.wormsoft.ru/api/gpt/chat/completions"
        )

    def test_keeps_full_endpoint(self):
        url = "https://ai.wormsoft.ru/api/gpt/chat/completions"
        assert _chat_completions_url(url) == url


class TestNormalizeAnalysis:
    def test_not_needed(self):
        result = normalize_analysis({"needed": False, "items": [{"expression": "go"}]})
        assert result == {"needed": False, "level": "", "items": [], "grammar": ""}

    def test_cleans_items_and_defaults_level(self):
        result = normalize_analysis({
            "needed": True,
            "items": [{
                "expression": "  look  forward to  ",
                "type": "  фразовый глагол ",
                "translation": "  ждать с нетерпением  ",
                "explanation": "  Используется  о  ожиданиях.  ",
            }],
            "grammar": "  После выражения используется -ing.  ",
        })
        assert result["needed"] is True
        assert result["level"] == "B1"
        assert result["items"] == [{
            "expression": "look forward to",
            "type": "фразовый глагол",
            "translation": "ждать с нетерпением",
            "explanation": "Используется о ожиданиях.",
        }]
        assert result["grammar"] == "После выражения используется -ing."

    def test_needed_true_without_valid_items_becomes_false(self):
        result = normalize_analysis({"needed": True, "items": [{"translation": "без выражения"}]})
        assert result["needed"] is False
        assert result["items"] == []