from datetime import date
from types import SimpleNamespace
from uuid import UUID

import pytest


import evals.adapters.policylens as adapter_module
from evals.adapters.policylens import PolicyLensAdapter
from evals.schemas.rag import RAGRequest


DOCUMENT_ID = UUID("11111111-1111-1111-1111-111111111111")
VERSION_ID = UUID("22222222-2222-2222-2222-222222222222")
CHUNK_ID = UUID("33333333-3333-3333-3333-333333333333")


def make_retrieval_item():
    chunk = SimpleNamespace(
        id=CHUNK_ID,
        content="Eligible farmer families can receive financial assistance.",
        section_path=["Eligibility"],
        page_numbers=[3],
        chunk_index=0,
    )

    document = SimpleNamespace(
        id=DOCUMENT_ID,
        title="Sample Policy Guidelines",
    )

    version = SimpleNamespace(
        id=VERSION_ID,
        version_label="2020",
        published_at=None,
        effective_from=None,
        effective_to=None,
    )

    return {
        "chunk": chunk,
        "document": document,
        "version": version,
        "distance": 0.2,
    }


def make_generated_answer():
    return SimpleNamespace(
        text="Eligible farmer families can receive assistance [S1].",
        provider="gemini",
        model="test-model",
        finish_reason="STOP",
        provider_attempts=(),
        prompt_token_count=None,
        candidates_token_count=None,
        thoughts_token_count=None,
        total_token_count=None,
    )


def test_successful_query_returns_standardized_response(monkeypatch):
    captured = {}

    def fake_retrieve(**kwargs):
        captured.update(kwargs)
        return [make_retrieval_item()]

    def fake_generate(**kwargs):
        return make_generated_answer()

    monkeypatch.setitem(
        adapter_module.RETRIEVERS,
        "vector",
        fake_retrieve,
    )
    monkeypatch.setattr(
        adapter_module,
        "generate_grounded_answer_result",
        fake_generate,
    )

    adapter = PolicyLensAdapter(
        db=object(),
        version_metadata_by_id={
            str(VERSION_ID): {
                "document_key": "sample_policy_guidelines",
                "version_key": "sample_policy_2019_06_21",
                "revision_date": "2019-06-21",
            }
        },
    )
    response = adapter.query(
        RAGRequest(question="Who is eligible under the policy?")
    )

    assert response.answer == (
        "Eligible farmer families can receive assistance [S1]."
    )

    assert len(response.retrieved_contexts) == 1
    assert response.retrieved_contexts[0].context_id == str(CHUNK_ID)
    assert response.retrieved_contexts[0].rank == 1
    assert response.retrieved_contexts[0].score == pytest.approx(0.8)
    
    context = response.retrieved_contexts[0]

    assert context.document_key == "sample_policy_guidelines"
    assert context.version_key == "sample_policy_2019_06_21"
    assert context.version_id == str(VERSION_ID)

    assert len(response.citations) == 1
    assert response.citations[0].citation_id == "S1"
    assert response.citations[0].context_id == str(CHUNK_ID)

    assert response.metadata["generation_status"] == "generated"
    assert captured["version_ids"] is None


def test_as_of_date_uses_version_resolver(monkeypatch):
    captured = {}

    def fake_retrieve(**kwargs):
        captured.update(kwargs)
        return [make_retrieval_item()]

    monkeypatch.setitem(
        adapter_module.RETRIEVERS,
        "vector",
        fake_retrieve,
    )

    def resolve_versions(as_of_date):
        assert as_of_date == date(2020, 4, 1)
        return [VERSION_ID]

    adapter = PolicyLensAdapter(
        db=object(),
        version_resolver=resolve_versions,
        retrieval_only=True,
        temporal_filter=True,
    )

    response = adapter.query(
        RAGRequest(
            question="Who is eligible?",
            as_of_date=date(2020, 4, 1),
        )
    )

    assert captured["version_ids"] == [VERSION_ID]
    assert response.metadata["generation_status"] == (
        "skipped_retrieval_only"
    )


def test_temporal_filter_requires_version_resolver():
    with pytest.raises(ValueError, match="version_resolver"):
        PolicyLensAdapter(
            db=object(),
            temporal_filter=True,
        )


def test_as_of_date_without_temporal_filter_uses_configured_versions(
    monkeypatch,
):
    captured = {}

    def fake_retrieve(**kwargs):
        captured.update(kwargs)
        return []

    monkeypatch.setitem(
        adapter_module.RETRIEVERS,
        "vector",
        fake_retrieve,
    )

    adapter = PolicyLensAdapter(
        db=object(),
        version_ids=[VERSION_ID],
        retrieval_only=True,
    )

    adapter.query(
        RAGRequest(
            question="Who is eligible?",
            as_of_date=date(2020, 4, 1),
        )
    )
    assert captured["version_ids"] == [VERSION_ID]


def test_no_retrieved_contexts_produces_abstention(monkeypatch):
    def fake_retrieve(**kwargs):
        return []

    def unexpected_generation(**kwargs):
        raise AssertionError(
            "Generation should not run without retrieved evidence."
        )

    monkeypatch.setitem(
        adapter_module.RETRIEVERS,
        "vector",
        fake_retrieve,
    )
    monkeypatch.setattr(
        adapter_module,
        "generate_grounded_answer_result",
        unexpected_generation,
    )

    adapter = PolicyLensAdapter(db=object())

    response = adapter.query(
        RAGRequest(question="Who is eligible?")
    )

    assert response.answer == adapter_module.ABSTENTION_MESSAGE
    assert response.retrieved_contexts == []
    assert response.citations == []
    assert response.metadata["generation_status"] == (
        "abstained_no_retrieved_chunks"
    )


def test_generation_receives_dataset_revision_date(monkeypatch):
    captured = {}

    def fake_retrieve(**kwargs):
        return [make_retrieval_item()]

    def fake_generate(**kwargs):
        captured.update(kwargs)
        return make_generated_answer()

    monkeypatch.setitem(
        adapter_module.RETRIEVERS,
        "vector",
        fake_retrieve,
    )
    monkeypatch.setattr(
        adapter_module,
        "generate_grounded_answer_result",
        fake_generate,
    )

    adapter = PolicyLensAdapter(
        db=object(),
        version_metadata_by_id={
            str(VERSION_ID): {
                "revision_date": "2019-06-21",
            }
        },
    )

    adapter.query(
        RAGRequest(
            question="Who is eligible?",
            as_of_date=date(2020, 4, 1),
        )
    )

    source = captured["sources"][0]

    assert source["version_label"] == ("2020 (revision date: 2019-06-21)")
