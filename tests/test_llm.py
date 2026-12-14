"""Checks the real Gemini wrapper's logic with the network call replaced by a stub."""

from types import SimpleNamespace

import pytest

from covercheck import config, llm


class StubModels:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    def generate_content(self, *, model, contents, config):
        self.calls.append(SimpleNamespace(model=model, contents=contents, config=config))
        out = self.outcomes.pop(0)
        if isinstance(out, Exception):
            raise out
        return SimpleNamespace(text=out)


def make_gemini(monkeypatch, outcomes):
    from google import genai

    stub = StubModels(outcomes)
    monkeypatch.setattr(genai, "Client", lambda api_key: SimpleNamespace(models=stub))
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)  # do not really wait in tests
    return llm.GeminiLLM(model="test-model", api_key="test-key"), stub


def test_gemini_sends_system_prompt_and_json_mode(monkeypatch):
    g, stub = make_gemini(monkeypatch, ['{"ok": true}'])
    assert g.generate_json("SYSTEM", "USER") == '{"ok": true}'
    call = stub.calls[0]
    assert call.model == "test-model" and call.contents == "USER"
    assert call.config.system_instruction == "SYSTEM"
    assert call.config.response_mime_type == "application/json"


def test_gemini_retries_on_rate_limit(monkeypatch):
    from google.genai import errors

    e429 = errors.ClientError(429, {"error": {"code": 429, "message": "quota", "status": "RESOURCE_EXHAUSTED"}})
    g, stub = make_gemini(monkeypatch, [e429, e429, '{"ok": 1}'])
    assert g.generate_json("S", "U") == '{"ok": 1}'
    assert len(stub.calls) == 3


def test_gemini_unknown_model_gives_helpful_error(monkeypatch):
    from google.genai import errors

    e404 = errors.ClientError(404, {"error": {"code": 404, "message": "not found", "status": "NOT_FOUND"}})
    g, _ = make_gemini(monkeypatch, [e404])
    with pytest.raises(llm.LLMError, match="list_models.py"):
        g.generate_json("S", "U")


def test_gemini_gives_up_after_max_retries(monkeypatch):
    from google.genai import errors

    e429 = errors.ClientError(429, {"error": {"code": 429, "message": "quota", "status": "RESOURCE_EXHAUSTED"}})
    g, stub = make_gemini(monkeypatch, [e429] * (config.LLM_MAX_RETRIES + 1))
    with pytest.raises(llm.LLMError, match="rate limit"):
        g.generate_json("S", "U")
    assert len(stub.calls) == config.LLM_MAX_RETRIES + 1


def test_missing_key_is_a_friendly_error():
    with pytest.raises(llm.LLMError, match="GEMINI_API_KEY"):
        llm.GeminiLLM(api_key=None)
    with pytest.raises(llm.LLMError, match="GROQ_API_KEY"):
        llm.GroqLLM(api_key=None)


def test_get_llm_fake_and_unknown():
    assert llm.get_llm("fake").name == "fake"
    with pytest.raises(llm.LLMError):
        llm.get_llm("nope")
