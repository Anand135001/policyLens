import json
from datetime import date

from evals.engine.runner import run_benchmark
from evals.schemas.rag import RAGResponse, RetrievedContext, Citation


class FakeRAGAdapter:
    """A small RAG implementation with no database dependency."""

    def __init__(self):
        self.received_request = None

    def query(self, request):
        self.received_request = request

        return RAGResponse(
            answer="Eligible farmers receive financial assistance [S1].",
            retrieved_contexts=[
                RetrievedContext(
                    context_id="chunk-123",
                    text="Eligible farmers receive financial assistance.",
                    document_key="sample_policy_guidelines",
                    version_key="sample_policy_2019_06_21",
                    version_label="2019",
                    revision_date=date(2019, 6, 21),
                    page_numbers=[3],
                    section="Eligibility",
                    rank=1,
                    score=0.91,
                    metadata={
                        "section_path": ["Eligibility"],
                    },
                )
            ],
            citations=[
                Citation(
                    citation_id="S1",
                    context_id="chunk-123",
                    quote="Eligible farmers receive financial assistance.",
                    metadata={"source": "fake"},
                )
            ],
            metadata={
                "generation_status": "generated",
                "provider": "fake",
                "model": "fake-model",
                "finish_reason": "STOP",
                "timing_ms": {
                    "retrieval": 3.0,
                    "generation": 5.0,
                },
            },
        )


def test_generic_runner_works_with_database_free_adapter(tmp_path):
    adapter = FakeRAGAdapter()

    case = {
        "case_id": "test-case-1",
        "question": "Who receives assistance?",
        "as_of_date": "2019-06-21",
        "answerable": True,
        "expected_answer": "Eligible farmers",
        "expected_facts": [],
        "gold_evidence_ids": ["evidence-1"],
        "stale_evidence_ids": [],
    }

    evidence = [
        {
            "evidence_id": "evidence-1",
            "version_key": "sample_policy_2019_06_21",
            "quote": "Eligible farmers receive financial assistance.",
            "section": "Eligibility",
            "page_number": 3,
        }
    ]

    output_path = tmp_path / "fake_run.jsonl"

    run_benchmark(
        adapter=adapter,
        cases=[case],
        evidence=evidence,
        output_path=output_path,
        run_id="test-run",
        system_metadata={
            "retrieval_only": False,
            "retrieval_method": "fake",
            "top_k": 5,
            "temporal_filter_applied": True,
        },
    )

    record = json.loads(output_path.read_text(encoding="utf-8"))

    assert adapter.received_request.case_id == "test-case-1"
    assert adapter.received_request.as_of_date == date(2019, 6, 21)

    assert record["case"]["case_id"] == "test-case-1"
    assert record["case"]["expected_facts"] == []

    assert record["retrieval"]["gold_evidence_found"] is True

    context = record["retrieval"]["retrieved_chunks"][0]

    assert context["version_key"] == "sample_policy_2019_06_21"
    assert context["document_key"] == "sample_policy_guidelines"
    assert context["revision_date"] == "2019-06-21"
    assert context["matched_evidence_ids"] == ["evidence-1"]
    assert context["metadata_verified_evidence_ids"] == [
        "evidence-1"
    ]

    assert record["generation"]["answer"].startswith("Eligible farmers")
    assert record["system"]["retrieval_method"] == "fake"

    assert record["generation"]["citations"] == [
        {
            "citation_id": "S1",
            "context_id": "chunk-123",
            "quote": "Eligible farmers receive financial assistance.",
            "metadata": {"source": "fake"},
        }
    ]
