from fastapi.testclient import TestClient

from examples.http_rag_demo.app import app


def test_demo_http_rag_returns_policy_lens_contract(monkeypatch):
    monkeypatch.delenv("POLICYLENS_DEMO_STALE_MODE", raising=False)
    client = TestClient(app)
    response = client.post(
        "/query",
        json={
            "case_id": "case-2025",
            "question": "How many days of paid annual leave do full-time employees receive?",
            "as_of_date": "2025-06-01",
            "metadata": {},
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["answer"].startswith("Full-time employees receive 22 days")
    assert body["retrieved_contexts"][0]["version_key"] == "demo_handbook_2025"
    assert body["citations"][0]["context_id"] == body["retrieved_contexts"][0]["context_id"]
    assert body["metadata"]["generation_status"] == "generated"


def test_demo_http_rag_can_expose_an_intentionally_stale_retrieval(monkeypatch):
    monkeypatch.setenv("POLICYLENS_DEMO_STALE_MODE", "1")
    client = TestClient(app)
    response = client.post(
        "/query",
        json={
            "question": "How many days of paid annual leave do full-time employees receive?",
            "as_of_date": "2025-06-01",
        },
    )
    assert response.status_code == 200
    assert response.json()["retrieved_contexts"][0]["version_key"] == "demo_handbook_2024"


def test_demo_http_rag_abstains_when_no_evidence_is_available():
    client = TestClient(app)
    response = client.post(
        "/query",
        json={
            "question": "What is the monthly mobile phone reimbursement?",
            "as_of_date": "2025-06-01",
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["retrieved_contexts"] == []
    assert body["metadata"]["generation_status"] == "abstained_no_retrieved_chunks"
    assert "couldn't find sufficient evidence" in body["answer"].casefold()



def test_demo_query_delay_is_disabled_by_default_and_bounded(monkeypatch):
    from examples.http_rag_demo.app import _query_delay_seconds

    monkeypatch.delenv("POLICYLENS_DEMO_QUERY_DELAY_SECONDS", raising=False)
    assert _query_delay_seconds() == 0

    monkeypatch.setenv("POLICYLENS_DEMO_QUERY_DELAY_SECONDS", "7.5")
    assert _query_delay_seconds() == 7.5

    monkeypatch.setenv("POLICYLENS_DEMO_QUERY_DELAY_SECONDS", "100")
    assert _query_delay_seconds() == 30

    monkeypatch.setenv("POLICYLENS_DEMO_QUERY_DELAY_SECONDS", "invalid")
    assert _query_delay_seconds() == 0
