import pytest
from pydantic import SecretStr

from app.services import answer


@pytest.fixture
def configure_both_providers(monkeypatch):
    monkeypatch.setattr(
        answer.settings,
        "gemini_api_key",
        SecretStr("test-gemini-key"),
    )
    monkeypatch.setattr(
        answer.settings,
        "openrouter_api_key",
        SecretStr("test-openrouter-key"),
    )


def test_gemini_success(monkeypatch, configure_both_providers):
    expected = answer.GeneratedText(
        text="The deadline is 31 December.",
        provider="gemini",
        finish_reason="STOP",
    )

    monkeypatch.setattr(
        answer,
        "_generate_with_gemini",
        lambda *args: expected,
    )

    result = answer._generate_text(
        system_instruction="Be accurate.",
        user_content="What is the deadline?",
        max_output_tokens=500,
    )

    assert result.text == expected.text
    assert result.provider == "gemini"


def test_openrouter_fallback_on_gemini_timeout(
    monkeypatch,
    configure_both_providers,
):
    def fail_gemini(*args):
        raise TimeoutError("Gemini request timed out")

    expected = answer.GeneratedText(
        text="The deadline is 31 December.",
        provider="openrouter",
        finish_reason="stop",
    )

    monkeypatch.setattr(
        answer,
        "_generate_with_gemini",
        fail_gemini,
    )
    monkeypatch.setattr(
        answer,
        "_generate_with_openrouter",
        lambda *args: expected,
    )

    result = answer._generate_text(
        system_instruction="Be accurate.",
        user_content="What is the deadline?",
        max_output_tokens=500,
    )

    assert result.provider == "openrouter"
    assert result.text == expected.text


def test_non_transient_gemini_error_does_not_fallback(
    monkeypatch,
    configure_both_providers,
):
    def fail_gemini(*args):
        raise ValueError("Invalid Gemini configuration")

    def unexpected_openrouter_call(*args):
        pytest.fail("OpenRouter should not be called")

    monkeypatch.setattr(
        answer,
        "_generate_with_gemini",
        fail_gemini,
    )
    monkeypatch.setattr(
        answer,
        "_generate_with_openrouter",
        unexpected_openrouter_call,
    )

    with pytest.raises(answer.GenerationProviderError):
        answer._generate_text(
            system_instruction="Be accurate.",
            user_content="Test",
            max_output_tokens=500,
        )


def test_no_provider_configured(monkeypatch):
    monkeypatch.setattr(
        answer.settings,
        "gemini_api_key",
        None,
    )
    monkeypatch.setattr(
        answer.settings,
        "openrouter_api_key",
        None,
    )

    with pytest.raises(answer.GenerationProviderError):
        answer._generate_text(
            system_instruction="Be accurate.",
            user_content="Test",
            max_output_tokens=500,
        )


def test_version_comparison_detects_truncated_output(monkeypatch):
    truncated = answer.GeneratedText(
        text="Incomplete comparison",
        provider="gemini",
        finish_reason="MAX_TOKENS",
    )

    monkeypatch.setattr(
        answer,
        "_generate_text",
        lambda **kwargs: truncated,
    )

    sources = [
        {
            "source_id": "OLD-S1",
            "document_title": "Test Policy",
            "pages": [1],
            "section": ["Eligibility"],
            "content": "Old eligibility criteria.",
        }
    ]

    with pytest.raises(answer.GenerationOutputTruncatedError):
        answer.generate_version_comparison(
            question="What changed?",
            older_label="January 2025",
            newer_label="August 2025",
            older_sources=sources,
            newer_sources=sources,
        )
