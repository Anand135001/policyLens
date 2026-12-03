import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from app.services.answer import ProviderAttempt
from evals.run_benchmark import serialize_provider_attempts


def json_round_trip(attempts):
    """Simulate writing and reading provider attempts as JSON."""
    serialized = serialize_provider_attempts(attempts)
    return json.loads(json.dumps(serialized))


def test_gemini_success_serialization():
    attempts = (
        ProviderAttempt(
            provider="gemini",
            model="gemini-3.8-flash",
            status="success",
        ),
    )

    result = json_round_trip(attempts)

    assert len(result) == 1
    assert result[0]["provider"] == "gemini"
    assert result[0]["status"] == "success"
    assert result[0]["model"] == "gemini-3.8-flash"


def test_gemini_failure_openrouter_success_serialization():
    attempts = (
        ProviderAttempt(
            provider="gemini",
            model="gemini-3.8-flash",
            status="failed",
            error_type="TimeoutError",
            error="Gemini timed out",
        ),
        ProviderAttempt(
            provider="openrouter",
            model="openrouter/free",
            status="success",
        ),
    )

    result = json_round_trip(attempts)

    assert len(result) == 2
    assert result[0]["provider"] == "gemini"
    assert result[0]["status"] == "failed"
    assert result[0]["error_type"] == "TimeoutError"

    assert result[1]["provider"] == "openrouter"
    assert result[1]["status"] == "success"


def test_both_provider_failures_serialization():
    attempts = (
        ProviderAttempt(
            provider="gemini",
            model="gemini-3.8-flash",
            status="failed",
            error_type="ClientError",
            error="Quota exceeded",
        ),
        ProviderAttempt(
            provider="openrouter",
            model="openrouter/free",
            status="failed",
            error_type="RuntimeError",
            error="Empty response",
        ),
    )

    result = json_round_trip(attempts)

    assert len(result) == 2
    assert all(item["status"] == "failed" for item in result)
    assert result[0]["error"] == "Quota exceeded"
    assert result[1]["error"] == "Empty response"


def test_retrieval_only_has_no_provider_attempts():
    result = json_round_trip(())

    assert result == []