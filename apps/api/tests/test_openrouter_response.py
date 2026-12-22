import json

import pytest
from pydantic import SecretStr

from app.services import answer


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        if isinstance(self.payload, Exception):
            raise self.payload
        return self.payload


def install_fake_response(monkeypatch, payload):
    captured = {}

    monkeypatch.setattr(
        answer.settings,
        "openrouter_api_key",
        SecretStr("test-openrouter-key"),
    )

    class FakeClient:
        def __init__(self, timeout):
            captured["timeout"] = timeout

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, *, headers, json):
            captured["url"] = url
            captured["headers"] = headers
            captured["payload"] = json
            return FakeResponse(payload)

    monkeypatch.setattr(answer.httpx, "Client", FakeClient)

    return captured


def test_openrouter_success_extracts_text_and_token_usage(monkeypatch):
    payload = {
        "id": "response-123",
        "model": "test/model",
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": "  The answer is 42.  ",
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 120,
            "completion_tokens": 50,
            "total_tokens": 170,
            "completion_tokens_details": {
                "reasoning_tokens": 15,
            },
        },
    }

    captured = install_fake_response(monkeypatch, payload)

    result = answer._generate_with_openrouter(
        "Be accurate.",
        "What is the answer?",
        500,
    )

    assert result.text == "The answer is 42."
    assert result.provider == "openrouter"
    assert result.finish_reason == "stop"

    # These assertions currently expose missing token extraction.
    assert result.prompt_token_count == 120
    assert result.candidates_token_count == 50
    assert result.thoughts_token_count == 15
    assert result.total_token_count == 170

    assert captured["timeout"] == 60.0
    assert captured["url"].endswith("/chat/completions")
    assert captured["headers"]["Authorization"] == "Bearer test-openrouter-key"
    assert captured["payload"]["model"] == answer.settings.openrouter_model
    assert captured["payload"]["messages"][0]["role"] == "system"
    assert captured["payload"]["messages"][1]["role"] == "user"


def test_openrouter_response_without_choices_is_rejected(monkeypatch):
    install_fake_response(monkeypatch, {"choices": []})

    with pytest.raises(
        answer.GenerationProviderError,
        match="no completion choices",
    ):
        answer._generate_with_openrouter("System", "Question", 500)


def test_openrouter_empty_content_is_rejected(monkeypatch):
    payload = {
        "choices": [
            {
                "message": {"content": "   "},
                "finish_reason": "stop",
            }
        ]
    }

    install_fake_response(monkeypatch, payload)

    with pytest.raises(
        answer.GenerationProviderError,
        match="empty response",
    ):
        answer._generate_with_openrouter("System", "Question", 500)


def test_openrouter_refusal_is_distinguished_from_empty_content(monkeypatch):
    payload = {
        "choices": [
            {
                "message": {
                    "content": None,
                    "refusal": "The request was refused.",
                },
                "finish_reason": "stop",
            }
        ]
    }

    install_fake_response(monkeypatch, payload)

    with pytest.raises(
        answer.GenerationProviderError,
        match="refusal",
    ):
        answer._generate_with_openrouter("System", "Question", 500)


def test_openrouter_tool_call_is_not_misclassified_as_empty_content(monkeypatch):
    payload = {
        "choices": [
            {
                "message": {
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_123",
                            "type": "function",
                            "function": {
                                "name": "example_tool",
                                "arguments": "{}",
                            },
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ]
    }

    install_fake_response(monkeypatch, payload)

    with pytest.raises(
        answer.GenerationProviderError,
        match="tool call",
    ):
        answer._generate_with_openrouter("System", "Question", 500)


def test_openrouter_invalid_json_is_reported_as_provider_error(monkeypatch):
    invalid_json = json.JSONDecodeError(
        "Invalid JSON",
        "not-json",
        0,
    )

    install_fake_response(monkeypatch, invalid_json)

    with pytest.raises(
        answer.GenerationProviderError,
        match="invalid JSON",
    ):
        answer._generate_with_openrouter("System", "Question", 500)


def test_openrouter_malformed_message_is_reported_cleanly(monkeypatch):
    payload = {
        "choices": [
            {
                "message": None,
                "finish_reason": "stop",
            }
        ]
    }

    install_fake_response(monkeypatch, payload)

    with pytest.raises(
        answer.GenerationProviderError,
        match="malformed",
    ):
        answer._generate_with_openrouter("System", "Question", 500)


def test_openrouter_non_list_choices_are_rejected(monkeypatch):
    payload = {"choices": {"unexpected": "shape"}}

    install_fake_response(monkeypatch, payload)

    with pytest.raises(
        answer.GenerationProviderError,
        match="malformed",
    ):
        answer._generate_with_openrouter("System", "Question", 500)
