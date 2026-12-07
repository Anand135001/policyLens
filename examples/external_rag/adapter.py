"""Adapter that connects the standalone external RAG service to PolicyLens."""

from __future__ import annotations

from time import perf_counter

from evals.schemas.rag import RAGRequest, RAGResponse, RetrievedContext

from examples.external_rag.service import StandaloneExternalRAGService


class ExternalServiceAdapter:
    """Translate the external service's results into PolicyLens RAG schemas."""

    def __init__(self, service: StandaloneExternalRAGService, *, top_k: int = 3) -> None:
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        self._service = service
        self._top_k = top_k

    def query(self, request: RAGRequest) -> RAGResponse:
        started = perf_counter()
        hits = self._service.search(
            request.question,
            as_of_date=request.as_of_date,
            top_k=self._top_k,
        )
        retrieval_ms = (perf_counter() - started) * 1000

        contexts = [
            RetrievedContext(
                context_id=hit.chunk.chunk_id,
                text=hit.chunk.text,
                source_id=hit.chunk.document_key,
                source_name=hit.chunk.document_title,
                document_key=hit.chunk.document_key,
                # This is the critical mapping: the value must match the
                # benchmark dataset's versions.jsonl/evidence.jsonl version_key.
                version_key=hit.chunk.version_key,
                version_label=hit.chunk.version_label,
                revision_date=hit.chunk.revision_date,
                page_numbers=[hit.chunk.page_number],
                section=hit.chunk.section,
                rank=rank,
                score=hit.score,
                metadata={
                    "section_path": [hit.chunk.section],
                    "retrieval_backend": "standalone_external_demo",
                },
            )
            for rank, hit in enumerate(hits, start=1)
        ]

        return RAGResponse(
            answer="",
            retrieved_contexts=contexts,
            citations=[],
            metadata={
                "generation_status": "skipped_retrieval_only",
                "retrieval_method": "external_lexical_demo",
                "timing_ms": {"retrieval": retrieval_ms, "generation": None},
            },
        )

