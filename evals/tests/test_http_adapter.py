from datetime import date
import json

import httpx
import pytest

from evals.adapters.http import HttpRAGAdapter, RAGConnectionError
from evals.schemas.rag import RAGRequest


def make_response(**overrides):
    body = {
        "answer": "The policy provides 22 days of annual leave. [S1]",
        "retrieved_contexts": [
            {
                "context_id": "chunk-2025",
                "text": (
                    "Full-time employees receive 22 days of paid annual leave "
                    "each calendar year."
                ),
                "source_name": "Employee Handbook",
                "document_key": "employee_handbook",
                "version_key": "employee_handbook_2025_01_01",
                "version_label": "2025 edition",
                "revision_date": "2025-01-01",
                "page_numbers": [4],
                "section": "Annual Leave",
                "rank": 1,
                "score": 0.91,
            }
        ],
        "citations": [{"citation_id": "S1", "context_id": "chunk-2025"}],
        "metadata": {
            "generation_status": "generated",
            "timing_ms": {"retrieval": 10.5, "generation": 80.2},
        },
    }
    body.update(overrides)
    return body


def test_http_adapter_sends_standard_request_and_parses_response():
    captured = {}

    def handler(request):
        captured["request"] = request
        return httpx.Response(200, json=make_response())

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with HttpRAGAdapter("http://rag.test/query", top_k=4, client=client) as adapter:
        result = adapter.query(
            RAGRequest(
                case_id="case-1",
                question="How many annual leave days?",
                as_of_date=date(2025, 6, 1),
                metadata={"tenant": "demo"},
            )
        )

    payload = json.loads(captured["request"].read())
    assert payload["case_id"] == "case-1"
    assert payload["as_of_date"] == "2025-06-01"
    assert payload["metadata"]["tenant"] == "demo"
    assert payload["metadata"]["policylens"]["top_k"] == 4
    assert payload["metadata"]["policylens"]["retrieval_only"] is False
    assert result.answer.startswith("The policy provides 22 days")
    assert result.retrieved_contexts[0].version_key == "employee_handbook_2025_01_01"
    assert result.citations[0].context_id == "chunk-2025"
    assert result.metadata["generation_status"] == "generated"
    assert "http_request_ms" in result.metadata


def test_http_adapter_sets_retrieval_only_status_when_server_omits_it():
    body = make_response(answer="", metadata={})
    client = httpx.Client(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=body))
    )
    with HttpRAGAdapter(
        "http://rag.test/query", retrieval_only=True, client=client
    ) as adapter:
        result = adapter.query(RAGRequest(question="A question"))
    assert result.metadata["generation_status"] == "skipped_retrieval_only"


def test_http_adapter_reports_http_status_and_response_body():
    client = httpx.Client(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(503, text="service unavailable")
        )
    )
    with HttpRAGAdapter("http://rag.test/query", client=client) as adapter:
        with pytest.raises(RAGConnectionError, match="HTTP 503.*service unavailable"):
            adapter.query(RAGRequest(question="A question"))


def test_http_adapter_does_not_follow_redirects():
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(
            307,
            headers={"Location": "http://127.0.0.1:2375/containers/json"},
            text="redirect not allowed",
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with HttpRAGAdapter("https://rag.test/query", client=client) as adapter:
        with pytest.raises(RAGConnectionError, match="HTTP 307"):
            adapter.query(RAGRequest(question="A question"))

    assert len(requests) == 1


def test_http_adapter_rejects_oversized_response(monkeypatch):
    from evals.adapters import http as http_adapter

    monkeypatch.setattr(http_adapter, "MAX_RESPONSE_BYTES", 16)
    client = httpx.Client(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, content=b"x" * 17)
        )
    )
    with HttpRAGAdapter("http://rag.test/query", client=client) as adapter:
        with pytest.raises(RAGConnectionError, match="configured size limit"):
            adapter.query(RAGRequest(question="A question"))


def test_http_adapter_rejects_invalid_json():
    client = httpx.Client(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, content=b"not-json")
        )
    )
    with HttpRAGAdapter("http://rag.test/query", client=client) as adapter:
        with pytest.raises(RAGConnectionError, match="invalid JSON"):
            adapter.query(RAGRequest(question="A question"))


def test_http_adapter_rejects_response_that_does_not_match_contract():
    body = make_response()
    body["retrieved_contexts"][0].pop("rank")
    client = httpx.Client(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=body))
    )
    with HttpRAGAdapter("http://rag.test/query", client=client) as adapter:
        with pytest.raises(RAGConnectionError, match="response contract"):
            adapter.query(RAGRequest(question="A question"))


def test_http_adapter_reports_connection_failure():
    def handler(request):
        raise httpx.ConnectError("refused", request=request)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with HttpRAGAdapter("http://rag.test/query", client=client) as adapter:
        with pytest.raises(RAGConnectionError, match="Could not reach"):
            adapter.query(RAGRequest(question="A question"))


def test_http_adapter_rejects_credentials_in_endpoint_url():
    with pytest.raises(ValueError, match="credentials"):
        HttpRAGAdapter("https://user:secret@rag.test/query")


def test_http_adapter_integrates_with_generic_evaluation_runner(tmp_path):
    from evals.engine.runner import run_benchmark

    client = httpx.Client(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=make_response()))
    )
    output_path = tmp_path / "external-run.jsonl"
    cases = [
        {
            "case_id": "case-1",
            "question": "How many annual leave days?",
            "as_of_date": "2025-06-01",
            "answerable": True,
            "expected_answer": "22 days",
            "gold_evidence_ids": ["ev-1"],
            "stale_evidence_ids": [],
        }
    ]
    evidence = [
        {
            "evidence_id": "ev-1",
            "version_key": "employee_handbook_2025_01_01",
            "quote": (
                "Full-time employees receive 22 days of paid annual leave "
                "each calendar year."
            ),
            "section": "Annual Leave",
            "page_number": 4,
        }
    ]
    with HttpRAGAdapter("http://rag.test/query", client=client) as adapter:
        result_path = run_benchmark(
            adapter,
            cases,
            evidence,
            output_path,
            run_id="http-run-1",
            system_metadata={"retrieval_only": False},
        )
    assert result_path == output_path
    line = output_path.read_text(encoding="utf-8").strip()
    assert '"gold_evidence_found": true' in line
    assert '"status": "generated"' in line
