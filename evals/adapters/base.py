
from typing import Protocol

from evals.schemas.rag import RAGRequest, RAGResponse


class RAGAdapter(Protocol):
    """
    Contract that every RAG system adapter must follow.

    The adapter receives a question and returns a standardized
    answer, retrieved contexts, citations, and metadata.
    """

    def query(self, request: RAGRequest) -> RAGResponse:
        """
        Execute a query against the connected RAG system.

        Args:
            request: Standardized evaluation request.

        Returns:
            Standardized RAG response.
        """
        ...
