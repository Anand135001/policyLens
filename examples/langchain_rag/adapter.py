"""Translate the LangChain application's output into PolicyLens schemas."""

from __future__ import annotations

import re
from datetime import date
from typing import Any

from evals.schemas.rag import Citation, RAGRequest, RAGResponse, RetrievedContext


class LangChainRAGAdapter:
    """Connect a LangChain RAG application to PolicyLens's generic runner."""

    def __init__(
        self,
        application: Any,
        *,
        top_k: int = 2,
        retrieval_only: bool = False,
    ) -> None:
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        self.application = application
        self.top_k = top_k
        self.retrieval_only = retrieval_only

    def query(self, request: RAGRequest) -> RAGResponse:
        """Run the external app and map its output to a standard RAGResponse."""
        result = self.application.query(
            request.question,
            as_of_date=request.as_of_date,
            generate=not self.retrieval_only,
        )

        contexts = []
        source_to_context: dict[str, str] = {}

        for rank, hit in enumerate(result.hits[: self.top_k], start=1):
            document = hit.document
            metadata = document.metadata
            context_id = str(document.id or metadata.get("chunk_id") or rank)
            source_label = f"S{rank}"
            source_to_context[source_label] = context_id

            contexts.append(
                RetrievedContext(
                    context_id=context_id,
                    text=document.page_content,
                    source_id=metadata.get("document_key"),
                    source_name=metadata.get("document_title"),
                    document_key=metadata.get("document_key"),
                    version_key=metadata.get("version_key"),
                    version_label=metadata.get("version_label"),
                    revision_date=(
                        date.fromisoformat(metadata["revision_date"])
                        if metadata.get("revision_date")
                        else None
                    ),
                    page_numbers=(
                        [int(metadata["page_number"])]
                        if metadata.get("page_number") is not None
                        else []
                    ),
                    section=metadata.get("section"),
                    rank=rank,
                    score=float(hit.score),
                    metadata={
                        "section_path": (
                            [metadata["section"]]
                            if metadata.get("section")
                            else []
                        ),
                        "retrieval_backend": "langchain_in_memory_vector_store",
                    },
                )
            )

        citations = []
        unresolved_citations = []

        for label in dict.fromkeys(re.findall(r"\[(S\d+)\]", result.answer)):
            context_id = source_to_context.get(label)

            if context_id is None:
                unresolved_citations.append(label)
                continue

            citations.append(
                Citation(
                    citation_id=label,
                    context_id=context_id,
                    metadata={"source_label": label},
                )
            )

        response_metadata = {
            "adapter": "langchain",
            "retrieval_method": "langchain_in_memory_vector_store",
            "generation_status": result.generation_status,
            "timing_ms": {
                "retrieval": round(result.retrieval_ms, 2),
                "generation": (
                    round(result.generation_ms, 2)
                    if result.generation_ms is not None
                    else None
                ),
            },
            "provider": result.provider,
            "model": result.model,
            "finish_reason": result.finish_reason,
            "provider_request_attempts": result.request_attempts,
            "provider_retry_policy": "single_attempt_diagnostic",
        }

        if result.error:
            response_metadata["error"] = result.error
        if result.provider_error:
            response_metadata["provider_error"] = result.provider_error
        if unresolved_citations:
            response_metadata["unresolved_citations"] = unresolved_citations

        return RAGResponse(
            answer=result.answer,
            retrieved_contexts=contexts,
            citations=citations,
            metadata=response_metadata,
        )
