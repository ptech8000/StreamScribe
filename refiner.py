"""AI-powered and rule-based note refinement for clean model-training transcripts."""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

REFINE_SYSTEM_PROMPT = """You are a meticulous transcript editor preparing clean, natural text notes for machine learning dataset training.

Your task is to refine raw live-captioned or speech-to-text transcripts:
1. Fix obvious speech-to-text mishearings using surrounding context (e.g., "I'll preach for now in this country" -> "are operational in this country", "grocery store Audi" -> "grocery store Aldi").
2. Remove stray/corrupted words that clearly do not belong, accidental speech-to-text repetitions/stutters, and meaningless filler artifacts.
3. Fix punctuation, capitalization, and sentence boundaries, and organize the text into clean, readable paragraphs separated by a blank line.
4. STRICTLY preserve the speaker's authentic voice, wording, dialect, and meaning. Do NOT summarize, do NOT add new ideas or commentary, and do NOT invent facts.

Return ONLY the refined note text with no preamble, no explanations, and no markdown code fences."""


@dataclass
class RefineResult:
    refined_text: str
    provider: str
    model: str


def basic_local_cleanup(text: str) -> str:
    """Fast offline cleanup: normalize whitespace, remove immediate word stutters, tidy punctuation."""
    if not text or not text.strip():
        return ""

    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text.strip()) if p.strip()]
    cleaned_paragraphs: list[str] = []

    for para in paragraphs:
        s = " ".join(para.split())
        # Collapse immediate repeated words like "the the" or "of having a of having a"
        s = re.sub(r"\b(\w+(?:\s+\w+){0,3})\s+\1\b", r"\1", s, flags=re.IGNORECASE)
        # Fix space before punctuation
        s = re.sub(r"\s+([.,!?;:])", r"\1", s)
        # Ensure space after sentence punctuation when followed by a letter
        s = re.sub(r"([.!?])([A-Za-z])", r"\1 \2", s)
        cleaned_paragraphs.append(s.strip())

    return "\n\n".join(cleaned_paragraphs).strip()


def _http_post_json(url: str, headers: dict[str, str], payload: dict, timeout: float = 60.0) -> dict:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return json.loads(raw)
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        try:
            err_json = json.loads(err_body)
            detail = err_json.get("error", {}).get("message") or err_body
        except Exception:
            detail = err_body
        raise RuntimeError(f"API error ({exc.code}): {detail[:300]}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Network error contacting AI API: {exc.reason}") from exc


def _discover_gemini_models(api_key: str) -> list[str]:
    """Query the Gemini API for models available to this API key that support generateContent."""
    url = f"https://generativelanguage.googleapis.com/v1beta/models?key={api_key}"
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=15.0) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
    except Exception:
        return []

    flash_models: list[str] = []
    other_models: list[str] = []
    for m in data.get("models") or []:
        methods = m.get("supportedGenerationMethods") or []
        if "generateContent" not in methods:
            continue
        name = (m.get("name") or "").removeprefix("models/")
        if not name or "embedding" in name or "tts" in name or "image" in name or "audio" in name:
            continue
        if "flash" in name:
            flash_models.append(name)
        elif "gemini" in name or "gemma" in name:
            other_models.append(name)

    # Prefer newest flash models first, then other gemini/gemma models
    flash_models.sort(reverse=True)
    other_models.sort(reverse=True)
    return flash_models + other_models


def _refine_with_gemini(text: str, api_key: str, model: str = "gemini-3.5-flash-lite") -> RefineResult:
    candidates_to_try = [model] if model != "gemini-3.5-flash-lite" else [
        "gemini-3.5-flash-lite",
        "gemini-3.5-flash",
        "gemini-2.5-flash-lite",
        "gemini-2.5-flash",
    ]
    last_err: Exception | None = None
    data: dict = {}
    used_model = model
    tried: set[str] = set()

    def _try_list(model_list: list[str]) -> bool:
        nonlocal last_err, data, used_model
        for candidate_model in model_list:
            if candidate_model in tried:
                continue
            tried.add(candidate_model)
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{candidate_model}:generateContent?key={api_key}"
            payload = {
                "systemInstruction": {"parts": [{"text": REFINE_SYSTEM_PROMPT}]},
                "contents": [{"role": "user", "parts": [{"text": text}]}],
                "generationConfig": {
                    "temperature": 0.2,
                },
            }
            for attempt in range(2):
                try:
                    data = _http_post_json(url, {"Content-Type": "application/json"}, payload)
                    used_model = candidate_model
                    last_err = None
                    return True
                except RuntimeError as exc:
                    last_err = exc
                    msg = str(exc)
                    if "(404)" in msg:
                        break
                    if any(code in msg for code in ("(503)", "(429)", "(500)", "(502)", "(504)")):
                        if attempt == 0:
                            time.sleep(1.5)
                            continue
                        break
                    raise
        return False

    if not _try_list(candidates_to_try):
        # Dynamically discover any other working models for this API key
        discovered = _discover_gemini_models(api_key)
        _try_list(discovered[:6])

    if last_err is not None:
        raise last_err

    candidates = data.get("candidates") or []
    if not candidates:
        raise RuntimeError("Gemini returned no candidates.")
    parts = (candidates[0].get("content") or {}).get("parts") or []
    refined = "".join(p.get("text", "") for p in parts).strip()
    if not refined:
        raise RuntimeError("Gemini returned an empty response.")
    return RefineResult(refined_text=refined, provider="gemini", model=used_model)


def _refine_with_openai(text: str, api_key: str, model: str = "gpt-4o-mini") -> RefineResult:
    url = "https://api.openai.com/v1/chat/completions"
    payload = {
        "model": model,
        "temperature": 0.2,
        "messages": [
            {"role": "system", "content": REFINE_SYSTEM_PROMPT},
            {"role": "user", "content": text},
        ],
    }
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    data = _http_post_json(url, headers, payload)
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError("OpenAI returned no choices.")
    refined = ((choices[0].get("message") or {}).get("content") or "").strip()
    if not refined:
        raise RuntimeError("OpenAI returned an empty response.")
    return RefineResult(refined_text=refined, provider="openai", model=model)


def resolve_api_key(provider: str, provided_key: str | None = None) -> str:
    if provided_key and provided_key.strip():
        return provided_key.strip()
    if provider == "gemini":
        return (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
    if provider == "openai":
        return (os.environ.get("OPENAI_API_KEY") or "").strip()
    return ""


def refine_note_text(
    text: str,
    *,
    provider: str = "gemini",
    api_key: str | None = None,
    model: str | None = None,
) -> RefineResult:
    """Refine a transcript note using Gemini, OpenAI, or local rule-based cleanup."""
    pre_cleaned = basic_local_cleanup(text)
    if not pre_cleaned:
        raise ValueError("Note text is empty.")

    prov = (provider or "gemini").strip().lower()
    if prov == "local":
        return RefineResult(refined_text=pre_cleaned, provider="local", model="rule-based")

    key = resolve_api_key(prov, api_key)
    if not key:
        env_name = "GEMINI_API_KEY" if prov == "gemini" else "OPENAI_API_KEY"
        raise ValueError(
            f"No API key provided for {prov}. Paste your key in AI Settings or set the {env_name} environment variable."
        )

    if prov == "gemini":
        return _refine_with_gemini(pre_cleaned, key, model=model or "gemini-3.5-flash-lite")
    if prov == "openai":
        return _refine_with_openai(pre_cleaned, key, model=model or "gpt-4o-mini")

    raise ValueError(f"Unsupported provider: {provider}")
