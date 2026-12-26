from datetime import timedelta

import pytest
from cryptography.fernet import Fernet
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

import app.models  # noqa: F401
from app.db.base import Base
from app.models.external_evaluation_job import ExternalEvaluationJob
from app.services.external_evaluation_jobs import (
    claim_next_job,
    complete_job,
    create_job,
    decrypt_bearer_token,
    encrypt_bearer_token,
    get_job,
    serialize_job,
    utcnow,
)


@pytest.fixture
def job_session_factory(tmp_path):
    engine = create_engine(
        f"sqlite:///{tmp_path / 'jobs.db'}",
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    try:
        yield factory
    finally:
        engine.dispose()


def sample_job(session, *, token_ciphertext=None):
    return create_job(
        session,
        endpoint="https://rag.example.test/query",
        project_name="demo-rag",
        bearer_token_ciphertext=token_ciphertext,
        timeout_seconds=30,
        top_k=5,
        mode="full",
        cases=[
            {
                "case_id": "case-1",
                "question": "How many days?",
                "as_of_date": "2025-01-01",
                "answerable": True,
                "expected_answer": "20 days",
                "expected_version_keys": ["v1"],
                "gold_evidence_ids": ["ev1"],
                "stale_evidence_ids": [],
            }
        ],
        evidence=[
            {
                "evidence_id": "ev1",
                "version_key": "v1",
                "quote": "20 days",
                "section": "Leave",
                "page_number": 1,
            }
        ],
    )


def test_bearer_token_is_encrypted_and_requires_a_key():
    key = Fernet.generate_key().decode("ascii")
    ciphertext = encrypt_bearer_token("super-secret-token", key)

    assert ciphertext is not None
    assert ciphertext != "super-secret-token"
    assert "super-secret-token" not in ciphertext
    assert decrypt_bearer_token(ciphertext, key) == "super-secret-token"

    with pytest.raises(ValueError, match="ENCRYPTION_KEY"):
        encrypt_bearer_token("super-secret-token", None)

    with pytest.raises(ValueError, match="configured external evaluation encryption key"):
        decrypt_bearer_token(ciphertext, Fernet.generate_key().decode("ascii"))


def test_job_survives_session_restart_and_public_status_hides_private_data(
    job_session_factory,
):
    key = Fernet.generate_key().decode("ascii")
    ciphertext = encrypt_bearer_token("private-token", key)

    with job_session_factory() as session:
        created = sample_job(session, token_ciphertext=ciphertext)
        job_id = created.job_id

    # A new database session sees the same queued job and encrypted payload.
    with job_session_factory() as session:
        persisted = get_job(session, job_id)
        assert persisted is not None
        assert persisted.status == "queued"
        assert persisted.cases_payload[0]["case_id"] == "case-1"
        assert persisted.evidence_payload[0]["evidence_id"] == "ev1"
        assert persisted.bearer_token_ciphertext == ciphertext
        assert decrypt_bearer_token(persisted.bearer_token_ciphertext, key) == "private-token"

        public = serialize_job(persisted)
        assert public["status"] == "queued"
        assert "endpoint" not in public
        assert "bearer_token_ciphertext" not in public
        assert "cases_payload" not in public
        assert "evidence_payload" not in public


def test_claim_uses_lease_and_reclaimed_job_fences_previous_worker(
    job_session_factory,
):
    with job_session_factory() as session:
        created = sample_job(session)
        job_id = created.job_id

    with job_session_factory() as session:
        first_claim = claim_next_job(session, worker_id="worker-a", lease_seconds=30)

    assert first_claim is not None
    assert first_claim["job_id"] == job_id
    assert first_claim["worker_id"] == "worker-a"
    assert first_claim["attempt_count"] == 1

    with job_session_factory() as session:
        row = session.get(ExternalEvaluationJob, job_id)
        assert row is not None
        row.lease_expires_at = utcnow() - timedelta(seconds=1)
        session.commit()

    with job_session_factory() as session:
        second_claim = claim_next_job(session, worker_id="worker-b", lease_seconds=30)

    assert second_claim is not None
    assert second_claim["worker_id"] == "worker-b"
    assert second_claim["attempt_count"] == 2

    # A stale worker cannot overwrite a result after another worker reclaimed it.
    assert complete_job(
        job_session_factory,
        job_id=job_id,
        worker_id="worker-a",
        run_id="stale-run",
        raw_file="stale.jsonl",
        score_file="stale_scores.json",
        case_count=1,
    ) is False

    assert complete_job(
        job_session_factory,
        job_id=job_id,
        worker_id="worker-b",
        run_id="fresh-run",
        raw_file="fresh.jsonl",
        score_file="fresh_scores.json",
        case_count=1,
    ) is True

    with job_session_factory() as session:
        completed = get_job(session, job_id)
        assert completed is not None
        assert completed.status == "succeeded"
        assert completed.run_id == "fresh-run"
        assert completed.attempt_count == 2



def test_separate_worker_executes_persisted_job_and_saves_score(
    monkeypatch,
    tmp_path,
    job_session_factory,
):
    from datetime import date
    import json

    from evals.schemas.rag import Citation, RAGResponse, RetrievedContext
    from app.services import external_evaluation_worker as worker

    class FakeAdapter:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def query(self, request):
            assert request.question == "How many days?"
            return RAGResponse(
                answer="Employees receive 20 days of annual leave. [S1]",
                retrieved_contexts=[
                    RetrievedContext(
                        context_id="chunk-1",
                        text="Employees receive 20 days of annual leave.",
                        document_key="handbook",
                        version_key="v1",
                        revision_date=date(2025, 1, 1),
                        page_numbers=[1],
                        section="Leave",
                        rank=1,
                        score=0.95,
                    )
                ],
                citations=[Citation(citation_id="S1", context_id="chunk-1")],
                metadata={
                    "generation_status": "generated",
                    "timing_ms": {"retrieval": 2.0, "generation": 3.0},
                },
            )

    monkeypatch.setattr(worker, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(worker, "HttpRAGAdapter", FakeAdapter)

    with job_session_factory() as session:
        queued = sample_job(session)
        job_id = queued.job_id

    did_work = worker.run_worker_once(
        worker_id="test-worker",
        session_factory=job_session_factory,
    )

    assert did_work is True

    with job_session_factory() as session:
        completed = get_job(session, job_id)
        assert completed is not None
        assert completed.status == "succeeded"
        assert completed.run_id
        assert completed.raw_file
        assert completed.score_file
        assert completed.attempt_count == 1

    score_path = tmp_path / "runs" / completed.score_file
    raw_path = tmp_path / "runs" / completed.raw_file
    assert score_path.is_file()
    assert raw_path.is_file()

    score = json.loads(score_path.read_text(encoding="utf-8"))
    assert score["case_count"] == 1
    assert score["cases"][0]["case_id"] == "case-1"
    assert score["cases"][0]["case_status"] == "passed"



def test_worker_heartbeat_interval_is_shorter_than_lease():
    from app.services.external_evaluation_worker import _heartbeat_interval

    assert _heartbeat_interval(15) == 5
    assert _heartbeat_interval(60) == 15
    assert _heartbeat_interval(10) >= 1
