from __future__ import annotations

import hashlib
import json
import os
import re
import urllib.error
import urllib.request
from typing import Any

PROMPT_VERSION = "phrase-analysis-v1"
DEFAULT_BASE_URL = "https://ai.wormsoft.ru/api/gpt"
DEFAULT_MODEL = "openai/gpt-5.4-mini"


class LLMError(RuntimeError):
    """Ошибка настройки или ответа внешнего LLM-провайдера."""


def _env_flag(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def analysis_settings() -> dict[str, Any]:
    api_key = (os.getenv("LLM_API_KEY") or os.getenv("WORMSOFT_API_KEY") or "").strip()
    base_url = (os.getenv("LLM_BASE_URL") or DEFAULT_BASE_URL).strip().rstrip("/")
    model = (os.getenv("LLM_MODEL") or DEFAULT_MODEL).strip()
    try:
        timeout = float(os.getenv("LLM_TIMEOUT", "90"))
        max_tokens = int(os.getenv("LLM_MAX_TOKENS", "700"))
        temperature = float(os.getenv("LLM_TEMPERATURE", "0.2"))
    except ValueError as exc:
        raise LLMError("Некорректные параметры LLM_TIMEOUT, LLM_MAX_TOKENS или LLM_TEMPERATURE") from exc
    return {
        "enabled": _env_flag("LLM_ENABLED", True) and bool(api_key),
        "api_key": api_key,
        "base_url": base_url,
        "model": model,
        "timeout": timeout,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }


def is_analysis_enabled() -> bool:
    try:
        return bool(analysis_settings()["enabled"])
    except LLMError:
        return False


def phrase_hash(text: str) -> str:
    normalized = " ".join(text.casefold().split())
    payload = f"{PROMPT_VERSION}\n{normalized}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _chat_completions_url(base_url: str) -> str:
    if base_url.endswith("/chat/completions"):
        return base_url
    return f"{base_url}/chat/completions"


def _extract_json(content: str) -> dict[str, Any]:
    text = content.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        raise LLMError("LLM вернула ответ без JSON-объекта")
    try:
        data = json.loads(text[start:end + 1])
    except json.JSONDecodeError as exc:
        raise LLMError("LLM вернула некорректный JSON") from exc
    if not isinstance(data, dict):
        raise LLMError("LLM вернула JSON не-объекта")
    return data


def _clean_text(value: Any, limit: int = 500) -> str:
    return " ".join(str(value or "").split())[:limit]


def normalize_analysis(data: dict[str, Any]) -> dict[str, Any]:
    needed = bool(data.get("needed", True))
    if not needed:
        return {"needed": False, "level": "", "items": [], "grammar": ""}
    raw_items = data.get("items") or []
    if not isinstance(raw_items, list):
        raw_items = []
    items = []
    for raw_item in raw_items[:12]:
        if not isinstance(raw_item, dict):
            continue
        expression = _clean_text(raw_item.get("expression"), 180)
        if not expression:
            continue
        items.append({
            "expression": expression,
            "type": _clean_text(raw_item.get("type"), 80),
            "translation": _clean_text(raw_item.get("translation"), 500),
            "explanation": _clean_text(raw_item.get("explanation"), 700),
        })
    return {
        "needed": bool(items),
        "level": _clean_text(data.get("level"), 20) or "B1",
        "items": items,
        "grammar": _clean_text(data.get("grammar"), 900),
    }


def correct_transcript_phrase(our_text: str, youtube_text: str) -> str:
    """Correct ASR text using YouTube captions while returning text only."""
    settings = analysis_settings()
    if not settings["enabled"]:
        return our_text
    system_prompt = (
        "Ты корректируешь расшифровку английской речи. YouTube-текст считается более точным. "
        "Верни только исправленный текст без кавычек, пояснений и markdown. "
        "Не добавляй слова, которых нет ни в одном из вариантов, не меняй смысл и не объединяй реплики."
    )
    payload = {
        "model": settings["model"],
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Наша расшифровка:\n{our_text}\n\nТекст YouTube:\n{youtube_text}"},
        ],
        "stream": False,
        "max_tokens": min(settings["max_tokens"], 300),
        "temperature": 0,
    }
    request = urllib.request.Request(
        _chat_completions_url(settings["base_url"]),
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Authorization": f"Bearer {settings['api_key']}", "Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=settings["timeout"]) as response:
            data = json.loads(response.read().decode("utf-8"))
        content = data["choices"][0]["message"]["content"]
        if isinstance(content, list):
            content = "".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
        return " ".join(str(content).strip().strip('`\"').split()) or our_text
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, KeyError, IndexError, TypeError, json.JSONDecodeError):
        return our_text


def analyze_phrase(text: str) -> dict[str, Any]:
    settings = analysis_settings()
    if not settings["enabled"]:
        raise LLMError("Разбор фраз не настроен: укажите LLM_API_KEY")
    phrase = " ".join(text.split()).strip()
    if not phrase:
        raise LLMError("Нельзя разобрать пустую фразу")
    if len(phrase) > 5000:
        raise LLMError("Фраза слишком длинная")

    system_prompt = (
        "Ты составляешь краткий лингвистический разбор английской фразы для русскоязычного изучающего язык. "
        "Разбирай только материалы не ниже уровня B1: сложную лексику, словосочетания, коллокации, идиомы, "
        "фразовые глаголы и значимые грамматические конструкции. Не объясняй простые общеупотребительные слова. "
        "Отвечай только валидным JSON без markdown. Формат: {\"needed\": boolean, \"level\": \"B1\", "
        "\"items\": [{\"expression\": string, \"type\": string, \"translation\": string, \"explanation\": string}], "
        "\"grammar\": string}. Если разбор не нужен, верни {\"needed\": false, \"items\": []}."
    )
    user_prompt = f"Разбери сложность фразы:\n\n{phrase}"
    payload = {
        "model": settings["model"],
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "stream": False,
        "max_tokens": settings["max_tokens"],
        "temperature": settings["temperature"],
    }
    request = urllib.request.Request(
        _chat_completions_url(settings["base_url"]),
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {settings['api_key']}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=settings["timeout"]) as response:
            response_data = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        raise LLMError(f"LLM-провайдер вернул ошибку {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise LLMError(f"Ошибка соединения с LLM-провайдером: {exc.reason}") from exc
    except TimeoutError as exc:
        raise LLMError("LLM-провайдер не ответил вовремя") from exc

    try:
        content = response_data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise LLMError("Неожиданный формат ответа LLM-провайдера") from exc
    if isinstance(content, list):
        content = "\n".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
    if not isinstance(content, str) or not content.strip():
        raise LLMError("LLM вернула пустой ответ")
    return normalize_analysis(_extract_json(content))