from types import SimpleNamespace

from fastapi.testclient import TestClient

from app.api.routes import external_evaluations as external
from app.main import app
from evals.schemas.rag import RAGResponse, RetrievedContext


client = TestClient(app)


def development_settings(
    *,
    enabled=True,
    allow_private=True,
    environment="development",
):
    return SimpleNamespace(
        environment=environment,
        external_evaluations_enabled=enabled,
        allow_private_rag_endpoints=allow_private,
    )


def test_external_evaluation_status_is_disabled_outside_development(monkeypatch):
    monkeypatch.setattr(
        external,
        "_settings",
        lambda: development_settings(environment="production"),
    )

    response = client.get("/api/v1/evaluations/external/status")

    assert response.status_code == 200
    assert response.json()["enabled"] is False
    assert response.json()["local_development_only"] is True


def test_external_connection_test_validates_response_contract(monkeypatch):
    monkeypatch.setattr(
        external,
        "_settings",
        lambda: development_settings(),
    )

    class FakeAdapter:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def query(self, request):
            assert request.question == "What is the leave policy?"
            return RAGResponse(
                retrieved_contexts=[
                    RetrievedContext(
                        context_id="chunk-1",
                        text="Employees receive 20 days of annual leave.",
                        rank=1,
                    )
                ]
            )

    monkeypatch.setattr(external, "HttpRAGAdapter", FakeAdapter)

    response = client.post(
        "/api/v1/evaluations/external/test",
        data={
            "endpoint": "http://127.0.0.1:8000/query",
            "test_question": "What is the leave policy?",
            "timeout_seconds": "10",
            "top_k": "5",
        },
    )

    assert response.status_code == 200
    assert response.json() == {
        "status": "connected",
        "endpoint_host": "127.0.0.1",
        "retrieved_context_count": 1,
        "message": "The endpoint returned a valid PolicyLens response.",
    }


def test_external_endpoint_rejects_private_addresses_when_not_allowed(
    monkeypatch,
):
    monkeypatch.setattr(
        external,
        "_settings",
        lambda: development_settings(allow_private=False),
    )
    monkeypatch.setattr(
        external.socket,
        "getaddrinfo",
        lambda *args, **kwargs: [
            (2, 1, 6, "", ("127.0.0.1", 80))
        ],
    )

    response = client.post(
        "/api/v1/evaluations/external/test",
        data={
            "endpoint": "https://example.com/query",
            "test_question": "Test question",
        },
    )

    assert response.status_code == 422
    assert "Private, loopback, and link-local" in response.json()["detail"]


def test_external_runner_can_be_disabled(monkeypatch):
    monkeypatch.setattr(
        external,
        "_settings",
        lambda: development_settings(enabled=False),
    )

    response = client.post(
        "/api/v1/evaluations/external/test",
        data={
            "endpoint": "http://127.0.0.1:8000/query",
            "test_question": "Test question",
        },
    )

    assert response.status_code == 503
    assert "local development environment" in response.json()["detail"]


def test_start_external_evaluation_validates_uploaded_benchmark_and_tracks_job(
    monkeypatch,
    tmp_path,
):
    from datetime import date
    import json

    from evals.schemas.rag import Citation, RAGResponse, RetrievedContext

    monkeypatch.setattr(
        external,
        "_settings",
        lambda: development_settings(),
    )
    monkeypatch.setattr(external, "_JOBS", {})
    monkeypatch.setattr(external, "RUNS_DIR", tmp_path / "runs")

    class ImmediateExecutor:
        def submit(self, function, **kwargs):
            function(**kwargs)

    class FakeAdapter:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def query(self, request):
            assert request.question == "How much leave?"
            return RAGResponse(
                answer="Employees receive 20 days of paid annual leave. [S1]",
                retrieved_contexts=[
                    RetrievedContext(
                        context_id="chunk-1",
                        text="Employees receive 20 days of paid annual leave.",
                        document_key="handbook",
                        version_key="v1",
                        revision_date=date(2025, 1, 1),
                        page_numbers=[1],
                        section="Leave",
                        rank=1,
                        score=0.95,
                    )
                ],
                citations=[
                    Citation(citation_id="S1", context_id="chunk-1")
                ],
                metadata={
                    "generation_status": "generated",
                    "timing_ms": {"retrieval": 2.0, "generation": 3.0},
                },
            )

    monkeypatch.setattr(external, "_EXECUTOR", ImmediateExecutor())
    monkeypatch.setattr(external, "HttpRAGAdapter", FakeAdapter)

    files = {
        "documents_file": (
            "documents.jsonl",
            '{"document_key":"handbook"}\n',
            "application/json",
        ),
        "versions_file": (
            "versions.jsonl",
            '{"version_key":"v1","document_key":"handbook","revision_date":"2025-01-01"}\n',
            "application/json",
        ),
        "evidence_file": (
            "evidence.jsonl",
            '{"evidence_id":"ev1","version_key":"v1","quote":"20 days","section":"Leave","page_number":1}\n',
            "application/json",
        ),
        "cases_file": (
            "cases.jsonl",
            '{"case_id":"c1","question":"How much leave?","as_of_date":"2025-02-01","answerable":true,"expected_answer":"20 days","expected_version_keys":["v1"],"gold_evidence_ids":["ev1"],"stale_evidence_ids":[]}\n',
            "application/json",
        ),
    }

    response = client.post(
        "/api/v1/evaluations/external/runs",
        data={
            "endpoint": "http://127.0.0.1:8000/query",
            "project_name": "Demo RAG",
            "timeout_seconds": "30",
            "top_k": "5",
            "mode": "full",
        },
        files=files,
    )

    assert response.status_code == 202
    started = response.json()
    assert started["status"] == "queued"
    assert started["case_count"] == 1

    job_response = client.get(
        f"/api/v1/evaluations/external/jobs/{started['job_id']}"
    )

    assert job_response.status_code == 200
    job = job_response.json()
    assert job["status"] == "succeeded"
    assert job["run_id"]
    assert job["case_count"] == 1

    score_path = tmp_path / "runs" / job["score_file"]
    assert score_path.is_file()
    score = json.loads(score_path.read_text(encoding="utf-8"))
    assert score["case_count"] == 1
    assert score["cases"][0]["case_id"] == "c1"
    assert score["cases"][0]["case_status"] == "passed"


def test_start_external_evaluation_rejects_invalid_jsonl(monkeypatch):
    monkeypatch.setattr(
        external,
        "_settings",
        lambda: development_settings(),
    )

    files = {
        "documents_file": ("documents.jsonl", "{}\n", "application/json"),
        "versions_file": ("versions.jsonl", "{}\n", "application/json"),
        "evidence_file": ("evidence.jsonl", "{}\n", "application/json"),
        # cases.jsonl is parsed before evidence and document annotations.
        "cases_file": ("cases.jsonl", "not-json\n", "application/json"),
    }

    response = client.post(
        "/api/v1/evaluations/external/runs",
        data={
            "endpoint": "http://127.0.0.1:8000/query",
            "project_name": "Demo RAG",
        },
        files=files,
    )

    assert response.status_code == 422
    assert "Invalid JSON" in response.json()["detail"]


def test_external_endpoint_rejects_invalid_port(monkeypatch):
    monkeypatch.setattr(
        external,
        "_settings",
        lambda: development_settings(),
    )

    response = client.post(
        "/api/v1/evaluations/external/test",
        data={
            "endpoint": "http://127.0.0.1:99999/query",
            "test_question": "Test question",
        },
    )

    assert response.status_code == 422
    assert "invalid port" in response.json()["detail"]
