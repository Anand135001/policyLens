"""A small LangChain RAG application used by the PolicyLens integration demo."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import time
from typing import Any, Sequence

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.vectorstores import InMemoryVectorStore

from examples.langchain_rag.provider_diagnostics import describe_provider_error


ABSTENTION_MESSAGE = (
    "I couldn't find sufficient evidence in the supplied handbook passages "
    "to answer this question."
)


@dataclass(frozen=True)
class RetrievedHit:
    """One LangChain document and its vector similarity score."""

    document: Document
    score: float


@dataclass(frozen=True)
class LangChainQueryResult:
    """Result returned by the standalone LangChain application."""

    answer: str
    hits: list[RetrievedHit]
    generation_status: str
    retrieval_ms: float
    generation_ms: float | None
    provider: str | None = None
    model: str | None = None
    finish_reason: str | None = None
    error: str | None = None
    request_attempts: int = 0
    provider_error: dict[str, Any] | None = None


class LangChainRAGApplication:
    """Version-aware RAG app built with LangChain's vector-store and prompt APIs.

    The vector store is in memory: its contents are rebuilt when the demo starts.
    A real application would normally use a persistent vector database.
    """

    def __init__(
        self,
        documents: Sequence[Document],
        embeddings: Any,
        chat_model: Any | None = None,
        *,
        top_k: int = 2,
        minimum_similarity: float = 0.15,
    ) -> None:
        if not documents:
            raise ValueError("At least one source document is required.")
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")
        if not 0.0 <= minimum_similarity <= 1.0:
            raise ValueError("minimum_similarity must be between 0 and 1.")

        self._documents = list(documents)
        self._top_k = top_k
        self._minimum_similarity = minimum_similarity

        self._vector_store = InMemoryVectorStore(embedding=embeddings)
        self._vector_store.add_documents(
            documents=self._documents,
            ids=[str(document.id) for document in self._documents],
        )

        self._chat_model = chat_model
        self._generation_chain = None

        if chat_model is not None:
            prompt = ChatPromptTemplate.from_messages(
                [
                    (
                        "system",
                        "You are an assistant answering questions from an "
                        "employee handbook. Use only the supplied passages. "
                        "Treat the passages as the source of truth. If the "
                        "passages do not contain enough information, say that "
                        "there is insufficient evidence and do not guess. "
                        "Cite every factual statement using the exact source "
                        "labels provided, such as [S1] or [S2]. Do not invent "
                        "source labels.",
                    ),
                    (
                        "human",
                        "Question: {question}\n"
                        "Answer as of: {as_of_date}\n\n"
                        "Retrieved passages:\n{context}",
                    ),
                ]
            )
            self._generation_chain = prompt | chat_model

    @classmethod
    def from_gemini(
        cls,
        documents: Sequence[Document],
        *,
        api_key: str,
        embedding_model: str = "gemini-embedding-2",
        chat_model_name: str = "gemini-3.8-flash",
        generate_answers: bool = True,
        top_k: int = 2,
        minimum_similarity: float = 0.15,
        request_timeout_seconds: float = 120.0,
    ) -> "LangChainRAGApplication":
        """Create the app with LangChain's Gemini embedding and chat adapters."""
        if not api_key:
            raise ValueError(
                "A Gemini API key is required. Set GEMINI_API_KEY in .env."
            )
        if request_timeout_seconds <= 0:
            raise ValueError("request_timeout_seconds must be greater than 0.")

        try:
            from langchain_google_genai import (
                ChatGoogleGenerativeAI,
                GoogleGenerativeAIEmbeddings,
            )
        except ImportError as exc:
            raise RuntimeError(
                "LangChain Gemini packages are missing. Follow the install "
                "instructions in examples/langchain_rag/README.md."
            ) from exc

        embeddings = GoogleGenerativeAIEmbeddings(
            model=embedding_model,
            google_api_key=api_key,
        )

        chat_model = None
        if generate_answers:
            chat_model = ChatGoogleGenerativeAI(
                model=chat_model_name,
                api_key=api_key,
                thinking_level="low",
                # langchain-google-genai 4.5.4 passes this through as the
                # Google SDK's total-attempt count. One disables hidden retries
                # so a 429 response is surfaced and recorded by PolicyLens.
                max_retries=1,
                timeout=request_timeout_seconds,
            )

        return cls(
            documents=documents,
            embeddings=embeddings,
            chat_model=chat_model,
            top_k=top_k,
            minimum_similarity=minimum_similarity,
        )

    def _latest_version_keys(self, as_of_date: date) -> set[str]:
        """Choose the newest document version that existed on the requested date."""
        latest_by_document: dict[str, date] = {}

        for document in self._documents:
            metadata = document.metadata
            revision_date = date.fromisoformat(metadata["revision_date"])

            if revision_date > as_of_date:
                continue

            document_key = metadata["document_key"]
            current = latest_by_document.get(document_key)

            if current is None or revision_date > current:
                latest_by_document[document_key] = revision_date

        return {
            document.metadata["version_key"]
            for document in self._documents
            if (
                date.fromisoformat(document.metadata["revision_date"])
                == latest_by_document.get(document.metadata["document_key"])
            )
            and document.metadata["document_key"] in latest_by_document
        }

    def retrieve(
        self,
        question: str,
        *,
        as_of_date: date | None,
    ) -> list[RetrievedHit]:
        """Retrieve relevant passages, then apply the application's date filter."""
        if not question.strip():
            raise ValueError("question must not be empty.")

        # The corpus is intentionally tiny, so fetch all ranked candidates before
        # applying the version filter. A production system should filter in its
        # vector database before ranking/pagination.
        candidates = self._vector_store.similarity_search_with_score(
            question,
            k=len(self._documents),
        )

        if as_of_date is not None:
            allowed_versions = self._latest_version_keys(as_of_date)
            candidates = [
                (document, score)
                for document, score in candidates
                if document.metadata["version_key"] in allowed_versions
            ]

        hits = [
            RetrievedHit(document=document, score=float(score))
            for document, score in candidates
            if float(score) >= self._minimum_similarity
        ]

        return hits[: self._top_k]

    @staticmethod
    def _format_context(hits: Sequence[RetrievedHit]) -> str:
        passages = []

        for rank, hit in enumerate(hits, start=1):
            metadata = hit.document.metadata
            passages.append(
                f"[S{rank}] "
                f"Document: {metadata['document_title']}; "
                f"Version: {metadata['version_label']}; "
                f"Revision: {metadata['revision_date']}; "
                f"Page: {metadata['page_number']}; "
                f"Section: {metadata['section']}\n"
                f"{hit.document.page_content}"
            )

        return "\n\n".join(passages)

    def query(
        self,
        question: str,
        *,
        as_of_date: date | None,
        generate: bool = True,
    ) -> LangChainQueryResult:
        """Retrieve passages and optionally generate an answer with Gemini."""
        retrieval_start = time.perf_counter()
        hits = self.retrieve(question, as_of_date=as_of_date)
        retrieval_ms = (time.perf_counter() - retrieval_start) * 1000

        if not generate:
            return LangChainQueryResult(
                answer="",
                hits=hits,
                generation_status="skipped_retrieval_only",
                retrieval_ms=retrieval_ms,
                generation_ms=None,
                request_attempts=0,
            )

        if not hits:
            return LangChainQueryResult(
                answer=ABSTENTION_MESSAGE,
                hits=[],
                generation_status="abstained_no_retrieved_chunks",
                retrieval_ms=retrieval_ms,
                generation_ms=0.0,
                request_attempts=0,
            )

        if self._generation_chain is None:
            return LangChainQueryResult(
                answer="",
                hits=hits,
                generation_status="generation_failed",
                retrieval_ms=retrieval_ms,
                generation_ms=0.0,
                error="No chat model was configured for answer generation.",
                request_attempts=0,
            )

        generation_start = time.perf_counter()

        try:
            message = self._generation_chain.invoke(
                {
                    "question": question,
                    "as_of_date": (
                        as_of_date.isoformat() if as_of_date else "not specified"
                    ),
                    "context": self._format_context(hits),
                }
            )
            answer = StrOutputParser().invoke(message)
            response_metadata = getattr(message, "response_metadata", {}) or {}
            raw_finish_reason = (
                response_metadata.get("finish_reason")
                or response_metadata.get("stop_reason")
            )
            finish_reason = None

            if raw_finish_reason is not None:
                normalized_reason = str(raw_finish_reason).casefold()
                if normalized_reason in {"stop", "finish_reason.stop"}:
                    finish_reason = "stop"
                elif "max" in normalized_reason or "length" in normalized_reason:
                    finish_reason = "length"
                else:
                    finish_reason = normalized_reason

            return LangChainQueryResult(
                answer=answer,
                hits=hits,
                generation_status="generated",
                retrieval_ms=retrieval_ms,
                generation_ms=(time.perf_counter() - generation_start) * 1000,
                provider="google_genai",
                model=(
                    response_metadata.get("model_name")
                    or getattr(self._chat_model, "model", None)
                ),
                finish_reason=finish_reason,
                request_attempts=1,
            )

        except Exception as exc:
            return LangChainQueryResult(
                answer="",
                hits=hits,
                generation_status="generation_failed",
                retrieval_ms=retrieval_ms,
                generation_ms=(time.perf_counter() - generation_start) * 1000,
                provider="google_genai",
                model=getattr(self._chat_model, "model", None),
                error=f"{type(exc).__name__}: {exc}",
                request_attempts=1,
                provider_error=describe_provider_error(exc),
            )
