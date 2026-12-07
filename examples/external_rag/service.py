"""A tiny standalone RAG application used to demonstrate external integration.

This module deliberately has no imports from PolicyLens. It represents an
independently implemented retrieval service with its own corpus and ranking.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date


_TOKEN_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)
_STOPWORDS = {
    "a", "an", "and", "are", "as", "by", "do", "does", "for", "from",
    "how", "in", "is", "may", "of", "on", "the", "to", "what", "when",
    "with", "would",
}


def tokenize(text: str) -> set[str]:
    """Return a small set of normalized terms for lexical matching."""
    return {
        token.casefold()
        for token in _TOKEN_RE.findall(text)
        if token.casefold() not in _STOPWORDS
    }


@dataclass(frozen=True)
class ExternalChunk:
    """A chunk in the independent application's own document store."""

    chunk_id: str
    text: str
    document_key: str
    document_title: str
    version_key: str
    version_label: str
    revision_date: date
    page_number: int
    section: str


@dataclass(frozen=True)
class ExternalSearchHit:
    """A search result returned by the independent application."""

    chunk: ExternalChunk
    score: float


class StandaloneExternalRAGService:
    """Small lexical retriever standing in for a separate RAG application.

    A real integration would replace this service with calls to the other
    application's SDK or HTTP API. The adapter does not need to change as long
    as the external service's returned fields can be mapped to RAGResponse.
    """

    def __init__(self, chunks: list[ExternalChunk]) -> None:
        if not chunks:
            raise ValueError("The external RAG corpus must contain at least one chunk")
        self._chunks = tuple(chunks)

    def search(
        self,
        question: str,
        *,
        as_of_date: date | None,
        top_k: int,
    ) -> list[ExternalSearchHit]:
        if top_k < 1:
            raise ValueError("top_k must be at least 1")

        query_terms = tokenize(question)
        if not query_terms:
            return []

        # Select only the latest revision of each document available on the
        # requested date. This is the external application's own version logic.
        eligible = [
            chunk
            for chunk in self._chunks
            if as_of_date is None or chunk.revision_date <= as_of_date
        ]
        latest_revision_by_document: dict[str, date] = {}
        for chunk in eligible:
            current = latest_revision_by_document.get(chunk.document_key)
            if current is None or chunk.revision_date > current:
                latest_revision_by_document[chunk.document_key] = chunk.revision_date

        active_chunks = [
            chunk
            for chunk in eligible
            if chunk.revision_date == latest_revision_by_document[chunk.document_key]
        ]

        hits: list[ExternalSearchHit] = []
        for chunk in active_chunks:
            chunk_terms = tokenize(chunk.text)
            overlap = len(query_terms & chunk_terms)
            if overlap == 0:
                continue

            # A simple normalized term-overlap score, not a production ranker.
            score = overlap / max(len(query_terms), 1)
            hits.append(ExternalSearchHit(chunk=chunk, score=score))

        hits.sort(
            key=lambda hit: (
                -hit.score,
                -hit.chunk.revision_date.toordinal(),
                hit.chunk.chunk_id,
            )
        )
        return hits[:top_k]
