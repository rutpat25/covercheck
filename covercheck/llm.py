"""Talking to the language model (the "generation" part of RAG).

Two free providers are supported, so you are never stuck if one changes its
free tier:
  * Google Gemini (default)  - get a key at https://aistudio.google.com
  * Groq (backup)            - get a key at https://console.groq.com
Switch with COVERCHECK_LLM_PROVIDER=gemini or groq in your .env file.

`FakeLLM` is used by the automated tests so they run without any key.
"""

from __future__ import annotations

import json
import re
import time

from . import config


class LLMError(RuntimeError):
    """A friendly error we can show in the app."""


def _temperature() -> float | None:
    return float(config.LLM_TEMPERATURE) if config.LLM_TEMPERATURE else None


class GeminiLLM:
    def __init__(self, model: str = config.GEMINI_MODEL, api_key: str | None = config.GEMINI_API_KEY):
        if not api_key:
            raise LLMError("GEMINI_API_KEY is missing. Put it in your .env file (see .env.example).")
        from google import genai

        self.client = genai.Client(api_key=api_key)
        self.model = model
        self.name = f"gemini:{model}"

    def generate_json(self, system: str, user: str) -> str:
        from google.genai import errors, types

        cfg = types.GenerateContentConfig(
            system_instruction=system,
            response_mime_type="application/json",
            temperature=_temperature(),
        )
        delay = 10.0
        for attempt in range(config.LLM_MAX_RETRIES + 1):
            try:
                resp = self.client.models.generate_content(model=self.model, contents=user, config=cfg)
                if not resp.text:
                    raise LLMError("The model returned an empty answer (it may have been blocked).")
                return resp.text
            except errors.APIError as exc:
                code = getattr(exc, "code", None)
                retryable = code == 429 or (isinstance(code, int) and code >= 500)
                if retryable and attempt < config.LLM_MAX_RETRIES:
                    print(f"  [llm] {code} from Gemini, waiting {delay:.0f}s then retrying...")
                    time.sleep(delay)
                    delay *= 2
                    continue
                if code == 404:
                    raise LLMError(
                        f"Gemini model '{self.model}' was not found. Run `python scripts/list_models.py` "
                        "and set GEMINI_MODEL to one of the names it prints."
                    ) from exc
                if code == 429:
                    raise LLMError("Free-tier rate limit reached. Wait a minute (or until tomorrow) and retry.") from exc
                raise LLMError(f"Gemini error {code}: {exc}") from exc
        raise LLMError("Gemini kept failing after retries.")


class GroqLLM:
    def __init__(self, model: str = config.GROQ_MODEL, api_key: str | None = config.GROQ_API_KEY):
        if not api_key:
            raise LLMError("GROQ_API_KEY is missing. Put it in your .env file (see .env.example).")
        from openai import OpenAI  # Groq speaks the same protocol as OpenAI

        self.client = OpenAI(api_key=api_key, base_url="https://api.groq.com/openai/v1")
        self.model = model
        self.name = f"groq:{model}"

    def generate_json(self, system: str, user: str) -> str:
        import openai

        delay = 10.0
        for attempt in range(config.LLM_MAX_RETRIES + 1):
            try:
                kwargs = {}
                if _temperature() is not None:
                    kwargs["temperature"] = _temperature()
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                    response_format={"type": "json_object"},
                    **kwargs,
                )
                return resp.choices[0].message.content or ""
            except openai.RateLimitError as exc:
                if attempt < config.LLM_MAX_RETRIES:
                    print(f"  [llm] rate limited by Groq, waiting {delay:.0f}s...")
                    time.sleep(delay)
                    delay *= 2
                    continue
                raise LLMError("Groq free-tier rate limit reached. Wait and retry.") from exc
            except openai.APIError as exc:
                raise LLMError(f"Groq error: {exc}") from exc
        raise LLMError("Groq kept failing after retries.")


class FakeLLM:
    """Deterministic stand-in for tests. Cites the first source it is given."""

    name = "fake"

    def __init__(self, verdict: str = "covered_with_conditions", raw: str | None = None):
        self.verdict = verdict
        self.raw = raw  # if set, returned as-is (lets tests simulate broken output)
        self.calls: list[tuple[str, str]] = []

    def generate_json(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        if self.raw is not None:
            return self.raw
        ids = re.findall(r"\[NCD ([\d.]+)\]", user)
        cite = ids[0] if ids else None
        if not cite:
            return json.dumps({"verdict": "no_national_policy", "one_line_answer": "Not found.",
                               "coverage_criteria": [], "documentation_checklist": [],
                               "limits_and_exclusions": [], "citations": [], "follow_up_question": None})
        return json.dumps(
            {
                "verdict": self.verdict,
                "one_line_answer": f"Covered when the conditions in NCD {cite} are met.",
                "coverage_criteria": [{"text": "Criterion from the policy.", "source": f"NCD {cite}"}],
                "documentation_checklist": [{"text": "Document the qualifying test.", "source": f"NCD {cite}"}],
                "limits_and_exclusions": [],
                "citations": [f"NCD {cite}"],
                "follow_up_question": None,
            }
        )


def get_llm(provider: str | None = None):
    provider = (provider or config.LLM_PROVIDER).lower()
    if provider == "gemini":
        return GeminiLLM()
    if provider == "groq":
        return GroqLLM()
    if provider == "fake":
        return FakeLLM()
    raise LLMError(f"Unknown COVERCHECK_LLM_PROVIDER '{provider}'. Use gemini, groq or fake.")
