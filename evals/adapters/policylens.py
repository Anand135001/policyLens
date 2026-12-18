import re
import sys
import time
from collections.abc import Callable, Sequence, Mapping
from dataclasses import asdict
from datetime import date
from pathlib import Path
from uuid import UUID

from sqlalchemy.orm import Session

# Make the existing API package importable from the project root.
API_DIR = Path(__file__).resolve().parents[2] / "apps" / "api"

if str(API_DIR) not in sys.path:
    sys.path.insert(0, str(API_DIR))

from app.services.answer import (
    GenerationProviderError,
    generate_grounded_answer_result,
)
from app.services.hybrid_retrieval import retrieve_hybrid_chunks
from app.services.keyword_phrase_retrieval import (
    retrieve_keyword_phrase_chunks,
)
from app.services.keyword_retrieval import retrieve_keyword_chunks
from app.services.retrieval import retrieve_chunks

from evals.schemas.rag import (
    Citation,
    RAGRequest,
    RAGResponse,
    RetrievedContext,
)


VersionResolver = Callable[[date], Sequence[UUID]]

ABSTENTION_MESSAGE = (
    "I couldn't find sufficient evidence in the uploaded documents "
    "to answer this question."
)

RETRIEVERS = {
    "vector": retrieve_chunks,
    "keyword": retrieve_keyword_chunks,
    "keyword_phrase": retrieve_keyword_phrase_chunks,
    "hybrid": retrieve_hybrid_chunks,
}


class PolicyLensAdapter:
    """
    Adapter that exposes the existing PolicyLens RAG pipeline
    through the standard RAGAdapter contract.
    """

    
    def __init__(
        self,
        db: Session,
        retriever: str = "vector",
        top_k: int = 5,
        version_ids: Sequence[UUID] | None = None,
        version_resolver: VersionResolver | None = None,
        temporal_filter: bool = False,
        retrieval_only: bool = False,
        version_metadata_by_id: Mapping[str, dict] | None = None,
    ):
        if retriever not in RETRIEVERS:
            raise ValueError(
                f"Unknown retriever: {retriever}. "
                f"Choose from: {', '.join(RETRIEVERS)}"
            )
    
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
    
        if temporal_filter and version_resolver is None:
            raise ValueError(
                "temporal_filter requires a version_resolver."
            )
    
        self.db = db
        self.retriever_name = retriever
        self.retrieval_function = RETRIEVERS[retriever]
        self.top_k = top_k
        self.version_ids = (
            list(version_ids) if version_ids is not None else None
        )
        self.version_resolver = version_resolver
        self.temporal_filter = temporal_filter
        self.retrieval_only = retrieval_only
        self.version_metadata_by_id = dict(
            version_metadata_by_id or {}
        )

    def query(self, request: RAGRequest) -> RAGResponse:
        
        # A temporal filter requires an evaluation date.
        if self.temporal_filter:
            if request.as_of_date is None:
                raise ValueError(
                    "as_of_date is required when temporal_filter is enabled."
                )
        
            version_ids = list(
                self.version_resolver(request.as_of_date)
            )
        else:
            # Search only the configured versions, if provided.
            version_ids = self.version_ids

        # 1. Retrieve relevant chunks.
        retrieval_start = time.perf_counter()

        results = self.retrieval_function(
            db=self.db,
            query=request.question,
            version_ids=version_ids,
            limit=self.top_k,
        )

        retrieval_ms = (
            time.perf_counter() - retrieval_start
        ) * 1000

        # 2. Convert database objects into standard contexts.
        contexts = []
        sources = []
        source_to_context = {}

        for rank, item in enumerate(results, start=1):
            chunk = item["chunk"]
            document = item["document"]
            version = item["version"]

            dataset_version_metadata = self.version_metadata_by_id.get(
                str(version.id),
                {},
            )
            revision_date = dataset_version_metadata.get("revision_date")
            source_version_label = version.version_label or "Unknown"
            
            if revision_date:
                source_version_label += (f" (revision date: {revision_date})")

            source_label = f"S{rank}"
            context_id = str(chunk.id)

            source_to_context[source_label] = context_id

            section_path = chunk.section_path or []
            section = " > ".join(
                str(part) for part in section_path
            )

            score = item.get("score")

            if score is None and item.get("distance") is not None:
                score = 1.0 - item["distance"]

            contexts.append(
                RetrievedContext(
                    context_id=context_id,
                    text=chunk.content,
                    source_id=source_label,
                    source_name=document.title,
                    document_id=str(document.id),
                    document_key=dataset_version_metadata.get("document_key"),
                    version_id=str(version.id),
                    version_key=dataset_version_metadata.get("version_key"),
                    version_label=version.version_label,
                    revision_date=(
                        date.fromisoformat(revision_date)
                        if revision_date
                        else None
                    ),
                    published_at=version.published_at,
                    effective_from=(
                        version.effective_from.date()
                        if version.effective_from
                        else None
                    ),
                    effective_to=(
                        version.effective_to.date()
                        if version.effective_to
                        else None
                    ),
                    page_numbers=chunk.page_numbers or [],
                    section=section or None,
                    rank=rank,
                    score=(
                        float(score)
                        if score is not None
                        else None
                    ),
                    metadata={
                        "chunk_id": str(chunk.id),
                        "chunk_index": chunk.chunk_index,
                        "retrieval_method": self.retriever_name,
                        "distance": item.get("distance"),
                        "keyword_score": item.get("keyword_score"),
                        "phrase_score": item.get("phrase_score"),
                        "vector_rank": item.get("vector_rank"),
                        "keyword_rank": item.get("keyword_rank"),
                        "section_path": section_path,
                        "phrase_score_breakdown": item.get("phrase_score_breakdown", {}),
                        "revision_date": revision_date,
                    },
                )
            )

            # Keep the input format expected by the existing generator.
            sources.append(
                {
                    "source_id": source_label,
                    "document_title": document.title,
                    "version_label": source_version_label,
                    "pages": chunk.page_numbers or [],
                    "section": section_path,
                    "content": chunk.content,
                }
            )

        # 3. Generate an answer or record why generation was skipped.
        answer = ""
        generation_status = "not_started"
        generation_metadata = {}
        generation_ms = None

        if self.retrieval_only:
            generation_status = "skipped_retrieval_only"

        elif not sources:
            answer = ABSTENTION_MESSAGE
            generation_status = "abstained_no_retrieved_chunks"

        else:
            generation_question = request.question

            if request.as_of_date is not None:
                generation_question = (
                    f"Answer this question as of "
                    f"{request.as_of_date.isoformat()}. "
                    f"Use the supplied version information when "
                    f"deciding which evidence applies.\n\n"
                    f"Question: {request.question}"
                )

            generation_start = time.perf_counter()

            try:
                generated = generate_grounded_answer_result(
                    question=generation_question,
                    sources=sources,
                )

                answer = generated.text
                generation_status = "generated"

                generation_metadata = {
                    "provider": generated.provider,
                    "model": generated.model,
                    "finish_reason": generated.finish_reason,
                    "provider_attempts": [
                        asdict(attempt)
                        for attempt in generated.provider_attempts
                    ],
                    "prompt_token_count": generated.prompt_token_count,
                    "candidates_token_count": generated.candidates_token_count,
                    "thoughts_token_count": generated.thoughts_token_count,
                    "total_token_count": generated.total_token_count,
                }

            except GenerationProviderError as exc:
                generation_status = "generation_failed"

                generation_metadata = {
                    "error": str(exc),
                    "provider_attempts": [
                        asdict(attempt)
                        for attempt in exc.provider_attempts
                    ],
                }

            finally:
                generation_ms = (
                    time.perf_counter() - generation_start
                ) * 1000

        # 4. Connect answer citations to the contexts they reference.
        citations = []
        unresolved_citations = []

        cited_labels = re.findall(r"\[(S\d+)\]", answer)

        for label in dict.fromkeys(cited_labels):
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

        # 5. Return only standardized data.
        metadata = {
            "adapter": "policylens",
            "retrieval_method": self.retriever_name,
            "top_k": self.top_k,
            "generation_status": generation_status,
            "timing_ms": {
                "retrieval": round(retrieval_ms, 2),
                "generation": (
                    round(generation_ms, 2)
                    if generation_ms is not None
                    else None
                ),
            },
            **generation_metadata,
        }

        if unresolved_citations:
            metadata["unresolved_citations"] = unresolved_citations

        return RAGResponse(
            answer=answer,
            retrieved_contexts=contexts,
            citations=citations,
            metadata=metadata,
        )
