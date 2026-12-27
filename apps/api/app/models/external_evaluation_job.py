from datetime import datetime
from typing import Any

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    Float,
    Index,
    Integer,
    JSON,
    String,
    Text,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


class ExternalEvaluationJob(Base):
    """Durable queue record for a local external-RAG evaluation."""

    __tablename__ = "external_evaluation_jobs"
    __table_args__ = (
        CheckConstraint(
            "status IN ('queued', 'running', 'succeeded', 'failed')",
            name="ck_external_evaluation_jobs_status",
        ),
        Index(
            "ix_external_evaluation_jobs_status_created_at",
            "status",
            "created_at",
        ),
        Index(
            "ix_external_evaluation_jobs_lease_expires_at",
            "lease_expires_at",
        ),
    )

    job_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="queued")

    project_name: Mapped[str] = mapped_column(String(80), nullable=False)
    endpoint: Mapped[str] = mapped_column(Text, nullable=False)
    bearer_token_ciphertext: Mapped[str | None] = mapped_column(Text)

    timeout_seconds: Mapped[float] = mapped_column(Float, nullable=False)
    top_k: Mapped[int] = mapped_column(Integer, nullable=False)
    mode: Mapped[str] = mapped_column(String(20), nullable=False)

    cases_payload: Mapped[list[dict[str, Any]]] = mapped_column(JSON, nullable=False)
    evidence_payload: Mapped[list[dict[str, Any]]] = mapped_column(JSON, nullable=False)
    case_count: Mapped[int] = mapped_column(Integer, nullable=False)

    run_id: Mapped[str | None] = mapped_column(String(80))
    raw_file: Mapped[str | None] = mapped_column(String(255))
    score_file: Mapped[str | None] = mapped_column(String(255))
    error: Mapped[str | None] = mapped_column(Text)

    attempt_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    worker_id: Mapped[str | None] = mapped_column(String(64))
    lease_expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
