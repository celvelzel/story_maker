"""A failure is reported by its kind and its size, never by its content."""
from __future__ import annotations

import json
import logging

import pytest

from src.utils.api_client import LLMClient, resolve_api_target
from src.utils.failures import safe_reason

SECRET = "SECRET-PROMPT-MARKER"


class _ProviderError(Exception):
    """An error that carries the body of the provider response."""

    status_code = 502

    def __str__(self) -> str:
        return "Error code: 502 - the body repeats " + SECRET


class _FakeUsage:
    prompt_tokens = 3
    completion_tokens = 5


class _FakeMessage:
    def __init__(self, content: str):
        self.content = content


class _FakeChoice:
    def __init__(self, content: str):
        self.message = _FakeMessage(content)


class _FakeResponse:
    def __init__(self, content: str):
        self.usage = _FakeUsage()
        self.choices = [_FakeChoice(content)]


class _FakeCompletions:
    def __init__(self, content: str):
        self._content = content

    def create(self, **kwargs):
        return _FakeResponse(self._content)


class _FakeClient:
    def __init__(self, content: str):
        self.chat = self
        self.completions = _FakeCompletions(content)


def test_the_reason_names_the_kind_and_the_status():
    assert safe_reason(_ProviderError()) == "_ProviderError(status=502)"
    assert safe_reason(ValueError("boom")) == "ValueError"
    assert safe_reason(None) == "no error"


def test_the_reason_does_not_repeat_the_body():
    assert SECRET not in safe_reason(_ProviderError())


def test_the_client_does_not_log_the_prompt(caplog):
    client = LLMClient()
    client._client = _FakeClient('{"ok": true}')

    with caplog.at_level(logging.INFO, logger="src.utils.api_client"):
        client.chat([{"role": "system", "content": "you are a storyteller " + SECRET}, {"role": "user", "content": "go"}])

    assert SECRET not in caplog.text
    assert "messages=2" in caplog.text


def test_the_client_does_not_log_the_answer_of_the_provider(caplog):
    client = LLMClient()
    client._client = _FakeClient('{"note": "' + SECRET + '"}')

    with caplog.at_level(logging.INFO, logger="src.utils.api_client"):
        client.chat_json([{"role": "user", "content": "extract"}])

    assert SECRET not in caplog.text


def test_the_failed_parse_does_not_log_the_answer(caplog):
    client = LLMClient()
    client._client = _FakeClient("not json at all " + SECRET)

    with caplog.at_level(logging.ERROR, logger="src.utils.api_client"):
        with pytest.raises(json.JSONDecodeError):
            client.chat_json([{"role": "user", "content": "extract"}])

    assert SECRET not in caplog.text
    assert "characters" in caplog.text


def test_the_local_client_asks_for_the_local_model():
    local = LLMClient(client_type="local")
    cloud = LLMClient(client_type="api")

    assert local._model_name() == local._settings.OPENAI_MODEL
    # The cloud client resolves its settings as one group, so the model
    # it asks for belongs to the group whose address is in use.  When no
    # Mimo address is configured, that is the OpenAI group -- asking the
    # Mimo provider for the Mimo model name against another provider's
    # address is exactly what the group rule exists to prevent.
    target = resolve_api_target(cloud._settings)
    assert cloud._model_name() == target.model
    if not target.base_url.startswith("https://api.xiaomimimo.com"):
        assert cloud._model_name() == cloud._settings.OPENAI_MODEL
