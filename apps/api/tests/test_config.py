
import pytest
from pydantic import ValidationError

from app.core.config import Settings


def test_settings_read_environment_variables(monkeypatch):
    monkeypatch.setenv("POLICYLENS_DEBUG", "true")
    monkeypatch.setenv("POLICYLENS_ENVIRONMENT", "testing")

    settings = Settings(_env_file=None)

    assert settings.debug is True
    assert settings.environment == "testing"


def test_settings_default_to_production_and_disable_external_runner(monkeypatch):
    monkeypatch.delenv("POLICYLENS_ENVIRONMENT", raising=False)
    monkeypatch.delenv("POLICYLENS_EXTERNAL_EVALUATIONS_ENABLED", raising=False)
    monkeypatch.delenv("POLICYLENS_ALLOW_PRIVATE_RAG_ENDPOINTS", raising=False)

    settings = Settings(_env_file=None)

    assert settings.environment == "production"
    assert settings.external_evaluations_enabled is False
    assert settings.allow_private_rag_endpoints is False


def test_settings_reject_invalid_environment(monkeypatch):
    monkeypatch.setenv("POLICYLENS_ENVIRONMENT", "invalid")

    with pytest.raises(ValidationError):
        Settings(_env_file=None)



def test_external_evaluation_lease_is_configurable_and_bounded(monkeypatch):
    monkeypatch.setenv("POLICYLENS_EXTERNAL_EVALUATION_LEASE_SECONDS", "15")
    settings = Settings(_env_file=None)
    assert settings.external_evaluation_lease_seconds == 15

    monkeypatch.setenv("POLICYLENS_EXTERNAL_EVALUATION_LEASE_SECONDS", "5")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)

    monkeypatch.setenv("POLICYLENS_EXTERNAL_EVALUATION_LEASE_SECONDS", "3601")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)
