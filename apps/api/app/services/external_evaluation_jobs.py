"""Persistence helpers for the external evaluation job queue."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any
from uuid import uuid4

from cryptography.fernet import Fernet, InvalidToken
from sqlalchemy import and_, or_, select, update
from sqlalchemy.orm import Session, sessionmaker

from app.models.external_evaluation_job import ExternalEvaluationJob


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def encrypt_bearer_token(
    token: str | None,
    encryption_key: str | None,
) -> str | None:
    """Encrypt a bearer token before storing it in the database."""
    normalized = (token or "").strip()
    if not normalized:
        return None
    if not encryption_key:
        raise ValueError(
            "A bearer token was supplied, but "
            "POLICYLENS_EXTERNAL_EVALUATION_ENCRYPTION_KEY is not configured."
        )
    try:
        cipher = Fernet(encryption_key.encode("ascii"))
        return cipher.encrypt(normalized.encode("utf-8")).decode("ascii")
    except (ValueError, UnicodeEncodeError) as exc:
        raise ValueError(
            "POLICYLENS_EXTERNAL_EVALUATION_ENCRYPTION_KEY must be a valid Fernet key."
        ) from exc


def decrypt_bearer_token(
    ciphertext: str | None,
    encryption_key: str | None,
) -> str | None:
    """Decrypt a queued job's bearer token in the worker process only."""
    if not ciphertext:
        return None
    if not encryption_key:
        raise ValueError(
            "Cannot decrypt the queued bearer token: the external evaluation "
            "encryption key is not configured."
        )
    try:
        cipher = Fernet(encryption_key.encode("ascii"))
        return cipher.decrypt(ciphertext.encode("ascii")).decode("utf-8")
    except (InvalidToken, ValueError, UnicodeEncodeError) as exc:
        raise ValueError(
            "Cannot decrypt the queued bearer token. Check that the configured "
            "external evaluation encryption key matches the key used when the job was queued."
        ) from exc


def create_job(
    session: Session,
    *,
    endpoint: str,
    project_name: str,
    bearer_token_ciphertext: str | None,
    timeout_seconds: float,
    top_k: int,
    mode: str,
    cases: list[dict[str, Any]],
    evidence: list[dict[str, Any]],
) -> ExternalEvaluationJob:
    now = utcnow()
    job = ExternalEvaluationJob(
        job_id=uuid4().hex,
        status="queued",
        project_name=project_name,
        endpoint=endpoint,
        bearer_token_ciphertext=bearer_token_ciphertext,
        timeout_seconds=timeout_seconds,
        top_k=top_k,
        mode=mode,
        cases_payload=cases,
        evidence_payload=evidence,
        case_count=len(cases),
        attempt_count=0,
        created_at=now,
        updated_at=now,
    )
    session.add(job)
    session.commit()
    session.refresh(job)
    return job


def claim_next_job(
    session: Session,
    *,
    worker_id: str,
    lease_seconds: int = 60,
) -> dict[str, Any] | None:
    """Atomically claim one queued or lease-expired job.

    SELECT FOR UPDATE SKIP LOCKED lets multiple worker processes claim
    different jobs without double-claiming the same row.
    """
    now = utcnow()
    candidate = session.scalar(
        select(ExternalEvaluationJob)
        .where(
            or_(
                ExternalEvaluationJob.status == "queued",
                and_(
                    ExternalEvaluationJob.status == "running",
                    ExternalEvaluationJob.lease_expires_at.is_not(None),
                    ExternalEvaluationJob.lease_expires_at <= now,
                ),
            )
        )
        .order_by(ExternalEvaluationJob.created_at.asc())
        .with_for_update(skip_locked=True)
        .limit(1)
    )
    if candidate is None:
        session.rollback()
        return None

    candidate.status = "running"
    candidate.worker_id = worker_id
    candidate.attempt_count += 1
    candidate.lease_expires_at = now + timedelta(seconds=lease_seconds)
    candidate.started_at = candidate.started_at or now
    candidate.updated_at = now
    candidate.error = None
    session.commit()

    return {
        "job_id": candidate.job_id,
        "project_name": candidate.project_name,
        "endpoint": candidate.endpoint,
        "bearer_token_ciphertext": candidate.bearer_token_ciphertext,
        "timeout_seconds": candidate.timeout_seconds,
        "top_k": candidate.top_k,
        "mode": candidate.mode,
        "cases": candidate.cases_payload,
        "evidence": candidate.evidence_payload,
        "case_count": candidate.case_count,
        "attempt_count": candidate.attempt_count,
        "worker_id": candidate.worker_id,
    }


def renew_lease(
    session_factory: sessionmaker,
    *,
    job_id: str,
    worker_id: str,
    lease_seconds: int = 60,
) -> bool:
    now = utcnow()
    with session_factory() as session:
        result = session.execute(
            update(ExternalEvaluationJob)
            .where(
                ExternalEvaluationJob.job_id == job_id,
                ExternalEvaluationJob.status == "running",
                ExternalEvaluationJob.worker_id == worker_id,
            )
            .values(
                lease_expires_at=now + timedelta(seconds=lease_seconds),
                updated_at=now,
            )
        )
        session.commit()
        return result.rowcount == 1


def complete_job(
    session_factory: sessionmaker,
    *,
    job_id: str,
    worker_id: str,
    run_id: str,
    raw_file: str,
    score_file: str,
    case_count: int,
) -> bool:
    now = utcnow()
    with session_factory() as session:
        result = session.execute(
            update(ExternalEvaluationJob)
            .where(
                ExternalEvaluationJob.job_id == job_id,
                ExternalEvaluationJob.status == "running",
                ExternalEvaluationJob.worker_id == worker_id,
            )
            .values(
                status="succeeded",
                run_id=run_id,
                raw_file=raw_file,
                score_file=score_file,
                case_count=case_count,
                error=None,
                worker_id=None,
                lease_expires_at=None,
                completed_at=now,
                updated_at=now,
            )
        )
        session.commit()
        return result.rowcount == 1


def fail_job(
    session_factory: sessionmaker,
    *,
    job_id: str,
    worker_id: str,
    error: str,
    run_id: str | None = None,
    raw_file: str | None = None,
) -> bool:
    now = utcnow()
    with session_factory() as session:
        result = session.execute(
            update(ExternalEvaluationJob)
            .where(
                ExternalEvaluationJob.job_id == job_id,
                ExternalEvaluationJob.status == "running",
                ExternalEvaluationJob.worker_id == worker_id,
            )
            .values(
                status="failed",
                run_id=run_id,
                raw_file=raw_file,
                error=error[:1600],
                worker_id=None,
                lease_expires_at=None,
                completed_at=now,
                updated_at=now,
            )
        )
        session.commit()
        return result.rowcount == 1


def get_job(session: Session, job_id: str) -> ExternalEvaluationJob | None:
    return session.get(ExternalEvaluationJob, job_id)


def serialize_job(job: ExternalEvaluationJob) -> dict[str, Any]:
    """Return public status only; never return endpoint credentials or payloads."""
    return {
        "job_id": job.job_id,
        "status": job.status,
        "project_name": job.project_name,
        "run_id": job.run_id,
        "case_count": job.case_count,
        "error": job.error,
        "created_at": job.created_at.isoformat() if job.created_at else None,
        "updated_at": job.updated_at.isoformat() if job.updated_at else None,
        "started_at": job.started_at.isoformat() if job.started_at else None,
        "completed_at": job.completed_at.isoformat() if job.completed_at else None,
        "attempt_count": job.attempt_count,
        "score_file": job.score_file,
    }
