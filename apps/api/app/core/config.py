from functools import lru_cache
from typing import Literal
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field, SecretStr


PROJECT_ROOT = Path(__file__).resolve().parents[4]

class Settings(BaseSettings):
    app_name: str = "PolicyLens API"
    app_version: str = "0.1.0"
    debug: bool = False

    environment: Literal[
        "development",
        "testing",
        "staging",
        "production",
    ] = "production"

    model_config = SettingsConfigDict(
        env_file= PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        env_prefix="POLICYLENS_",
        extra="ignore",
    )

    postgres_host: str = Field(
        default="127.0.0.1",
        validation_alias="POSTGRES_HOST",
    )
    postgres_port: int = Field(
        default=5432,
        validation_alias="POSTGRES_PORT",
    )
    postgres_db: str = Field(
        default="policylens",
        validation_alias="POSTGRES_DB",
    )
    postgres_user: str = Field(
        default="policylens",
        validation_alias="POSTGRES_USER",
    )
    postgres_password: SecretStr | None = Field(
        default=None,
        validation_alias="POSTGRES_PASSWORD",
    )

    gemini_api_key: SecretStr | None = Field(
        default=None,
        validation_alias="GEMINI_API_KEY",
    )
    
    embedding_model: str = "gemini-embedding-2"
    embedding_dimensions: int = 768

    generation_model: str = "gemini-3.8-flash" 


    openrouter_api_key: SecretStr | None = Field(
        default=None,
        validation_alias="OPENROUTER_API_KEY",
    )
    
    # The UI runner is deliberately local-development-only until authenticated,
    # isolated execution is available for hosted deployments.
    external_evaluations_enabled: bool = False
    allow_private_rag_endpoints: bool = False
    external_evaluation_encryption_key: SecretStr | None = None
    external_evaluation_lease_seconds: int = Field(default=60, ge=10, le=3600)

    openrouter_model: str = Field(
        default="openrouter/free",
        validation_alias="OPENROUTER_MODEL",
    )
    
    openrouter_base_url: str = Field(
        default="https://openrouter.ai/api/v1",
        validation_alias="OPENROUTER_BASE_URL",
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()