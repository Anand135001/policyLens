import json

from fastapi.testclient import TestClient

from app.api.routes import evaluations
from app.main import app


client = TestClient(app)


def write_score_file(directory, run_id, **overrides):
    data = {
        "run_id": run_id,
        "system": "vector",
        "top_k": 5,
        "case_count": 3,
        "retrieval_only": False,
        "case_status_counts": {"passed": 2, "failed": 1, "not_evaluated": 0},
        "diagnostic_counts": {"STALE_EVIDENCE": 1},
        "recall_at_k": 0.8,
        "precision_at_k": 0.4,
        "mrr": 0.75,
        "provider_success_rate": 0.9,
        "cases": [
            {"case_id": "case_1", "generation_status": "generated"}
        ],
    }
    data.update(overrides)

    path = directory / f"{run_id}_scores.json"
    path.write_text(
        json.dumps(data),
        encoding="utf-8",
    )

    return data


def test_list_evaluations_returns_summaries(monkeypatch, tmp_path):
    monkeypatch.setattr(evaluations, "RUNS_DIR", tmp_path)

    write_score_file(tmp_path, "run_20261220")
    write_score_file(tmp_path, "run_20261221")

    response = client.get("/api/v1/evaluations/")

    assert response.status_code == 200

    body = response.json()

    assert body["count"] == 2
    assert len(body["runs"]) == 2

    # Newest run appears first.
    assert body["runs"][0]["run_id"] == "run_20261221"

    # Summary responses should not contain individual cases.
    assert "cases" not in body["runs"][0]

    assert body["runs"][0]["recall_at_k"] == 0.8
    assert body["runs"][0]["case_status_counts"] == {
        "passed": 2,
        "failed": 1,
        "not_evaluated": 0,
    }
    assert body["runs"][0]["diagnostic_counts"] == {"STALE_EVIDENCE": 1}


def test_list_evaluations_returns_empty_list(monkeypatch, tmp_path):
    missing_directory = tmp_path / "missing"

    monkeypatch.setattr(
        evaluations,
        "RUNS_DIR",
        missing_directory,
    )

    response = client.get("/api/v1/evaluations/")

    assert response.status_code == 200
    assert response.json() == {
        "count": 0,
        "runs": [],
    }


def test_get_evaluation_returns_full_details(monkeypatch, tmp_path):
    monkeypatch.setattr(evaluations, "RUNS_DIR", tmp_path)

    expected = write_score_file(
        tmp_path,
        "run_20261221",
    )

    response = client.get(
        "/api/v1/evaluations/run_20261221"
    )

    assert response.status_code == 200
    assert response.json() == expected
    assert "cases" in response.json()


def test_get_evaluation_enriches_generated_abstention_from_raw_run(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(evaluations, "RUNS_DIR", tmp_path)

    write_score_file(
        tmp_path,
        "run_20261221",
        cases=[
            {
                "case_id": "unanswerable_case",
                "case_status": "passed",
                "generation_status": "abstained_no_retrieved_chunks",
                "answer_comparison": None,
            }
        ],
    )

    raw_run_path = tmp_path / "run_20261221.jsonl"
    raw_run_path.write_text(
        json.dumps(
            {
                "case": {"case_id": "unanswerable_case"},
                "generation": {
                    "status": "abstained_no_retrieved_chunks",
                    "answer": "I couldn't find sufficient evidence to answer this question.",
                },
            }
        ) + "\n",
        encoding="utf-8",
    )

    response = client.get("/api/v1/evaluations/run_20261221")

    assert response.status_code == 200
    scored_case = response.json()["cases"][0]
    assert scored_case["answer_comparison"] is None
    assert scored_case["generation"] == {
        "status": "abstained_no_retrieved_chunks",
        "answer": "I couldn't find sufficient evidence to answer this question.",
    }


def test_get_evaluation_returns_404_for_unknown_run(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(evaluations, "RUNS_DIR", tmp_path)

    response = client.get(
        "/api/v1/evaluations/unknown_run"
    )

    assert response.status_code == 404


def test_get_evaluation_rejects_invalid_run_id():
    response = client.get(
        "/api/v1/evaluations/../secret"
    )

    assert response.status_code == 404
