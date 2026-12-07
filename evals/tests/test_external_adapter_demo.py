from datetime import date

from evals.schemas.rag import RAGRequest

from examples.external_rag.adapter import ExternalServiceAdapter
from examples.external_rag.demo_data import CORPUS
from examples.external_rag.service import StandaloneExternalRAGService
from examples.external_rag.demo_data import CASES

def test_external_adapter_maps_external_chunks_to_standard_schema():
    service = StandaloneExternalRAGService(CORPUS)
    adapter = ExternalServiceAdapter(service, top_k=2)

    response = adapter.query(
        RAGRequest(
            case_id="annual-leave-2024",
            question="How many days of paid annual leave do full-time employees receive?",
            as_of_date=date(2024, 6, 1),
        )
    )

    assert response.metadata["generation_status"] == "skipped_retrieval_only"
    assert response.retrieved_contexts
    assert response.retrieved_contexts[0].version_key == "employee_handbook_2024_01_01"
    assert response.retrieved_contexts[0].revision_date == date(2024, 1, 1)
    assert "20 days" in response.retrieved_contexts[0].text


def test_external_service_uses_latest_version_available_as_of_date():
    service = StandaloneExternalRAGService(CORPUS)
    adapter = ExternalServiceAdapter(service, top_k=2)

    response = adapter.query(
        RAGRequest(
            question="How many days of paid annual leave do full-time employees receive?",
            as_of_date=date(2025, 6, 1),
        )
    )

    assert response.retrieved_contexts
    assert all(
        context.version_key == "employee_handbook_2025_01_01"
        for context in response.retrieved_contexts
    )
    assert "22 days" in response.retrieved_contexts[0].text


def test_external_demo_cases_have_explicit_answerability():
    assert all(
        type(case.get("answerable")) is bool
        for case in CASES
    )

    unanswerable_ids = [
        case["case_id"]
        for case in CASES
        if not case["answerable"]
    ]

    assert unanswerable_ids == [
        "external_unanswerable_mobile_reimbursement"
    ]
