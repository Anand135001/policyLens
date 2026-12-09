from datetime import date
from types import SimpleNamespace

from examples.langchain_rag.adapter import LangChainRAGAdapter
from evals.schemas.rag import RAGRequest


class FakeLangChainApplication:
    def __init__(self, result):
        self.result = result
        self.calls = []

    def query(self, question, *, as_of_date, generate):
        self.calls.append(
            {
                "question": question,
                "as_of_date": as_of_date,
                "generate": generate,
            }
        )
        return self.result


def make_result(answer="The allowance is 20 days [S1]."):
    document = SimpleNamespace(
        id="handbook-2024-annual-leave",
        page_content=(
            "Full-time employees receive 20 days of paid annual leave each "
            "calendar year."
        ),
        metadata={
            "document_key": "sample_employee_handbook",
            "document_title": "Sample Employee Handbook",
            "version_key": "employee_handbook_2024_01_01",
            "version_label": "2024 edition",
            "revision_date": "2024-01-01",
            "page_number": 4,
            "section": "Annual Leave",
        },
    )
    hit = SimpleNamespace(document=document, score=0.91)
    return SimpleNamespace(
        answer=answer,
        hits=[hit],
        generation_status="generated",
        retrieval_ms=12.5,
        generation_ms=45.6,
        provider="google_genai",
        model="gemini-test-model",
        finish_reason="stop",
        error=None,
        request_attempts=1,
        provider_error=None,
    )


def test_langchain_adapter_implements_policy_lens_protocol():
    application = FakeLangChainApplication(make_result())
    adapter = LangChainRAGAdapter(application)

    # The evaluator's Protocol is structural but not runtime_checkable.
    assert callable(getattr(adapter, "query", None))


def test_adapter_maps_context_metadata_and_citations():
    application = FakeLangChainApplication(make_result())
    adapter = LangChainRAGAdapter(application)

    response = adapter.query(
        RAGRequest(
            case_id="case-1",
            question="How many annual leave days?",
            as_of_date=date(2024, 6, 1),
        )
    )

    assert application.calls == [
        {
            "question": "How many annual leave days?",
            "as_of_date": date(2024, 6, 1),
            "generate": True,
        }
    ]
    assert response.answer == "The allowance is 20 days [S1]."
    assert len(response.retrieved_contexts) == 1

    context = response.retrieved_contexts[0]
    assert context.context_id == "handbook-2024-annual-leave"
    assert context.version_key == "employee_handbook_2024_01_01"
    assert context.revision_date == date(2024, 1, 1)
    assert context.page_numbers == [4]
    assert context.section == "Annual Leave"
    assert context.rank == 1
    assert context.score == 0.91

    assert len(response.citations) == 1
    assert response.citations[0].citation_id == "S1"
    assert response.citations[0].context_id == context.context_id
    assert response.metadata["generation_status"] == "generated"
    assert response.metadata["provider_request_attempts"] == 1
    assert response.metadata["provider_retry_policy"] == "single_attempt_diagnostic"


def test_retrieval_only_mode_does_not_request_answer_generation():
    result = make_result(answer="")
    result.generation_status = "skipped_retrieval_only"
    result.generation_ms = None
    application = FakeLangChainApplication(result)
    adapter = LangChainRAGAdapter(application, retrieval_only=True)

    response = adapter.query(
        RAGRequest(
            question="How many annual leave days?",
            as_of_date=date(2024, 6, 1),
        )
    )

    assert application.calls[0]["generate"] is False
    assert response.metadata["generation_status"] == "skipped_retrieval_only"
    assert response.metadata["timing_ms"]["generation"] is None
    assert response.citations == []


def test_adapter_records_citation_labels_that_do_not_resolve():
    application = FakeLangChainApplication(
        make_result(answer="The allowance is 20 days [S2].")
    )
    adapter = LangChainRAGAdapter(application)

    response = adapter.query(
        RAGRequest(question="How many days?", as_of_date=date(2024, 6, 1))
    )

    assert response.citations == []
    assert response.metadata["unresolved_citations"] == ["S2"]


def test_adapter_preserves_provider_error_diagnostics():
    result = make_result()
    result.generation_status = "generation_failed"
    result.answer = ""
    result.error = "GoogleRateLimitError: HTTP 429 RESOURCE_EXHAUSTED"
    result.provider_error = {
        "error_type": "GoogleRateLimitError",
        "http_status_code": 429,
        "category": "rate_limit",
        "retryable": True,
        "suggested_retry_delay_seconds": 30.0,
    }
    application = FakeLangChainApplication(result)
    adapter = LangChainRAGAdapter(application)

    response = adapter.query(
        RAGRequest(question="How many annual leave days?", as_of_date=date(2024, 6, 1))
    )

    assert response.metadata["provider_error"]["http_status_code"] == 429
    assert response.metadata["provider_error"]["category"] == "rate_limit"
    assert response.metadata["provider_request_attempts"] == 1
