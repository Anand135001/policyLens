
from datetime import date, datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class RAGRequest(BaseModel):
    """
    Input sent by PolicyLens to a connected RAG system.
    """

    model_config = ConfigDict(extra="forbid")

    case_id: str | None = None
    question: str = Field(min_length=1)
    as_of_date: date | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievedContext(BaseModel):
    """
    A passage retrieved by the connected RAG system.
    """

    model_config = ConfigDict(extra="forbid")

    # Prefer the original chunk ID when the system provides one.
    context_id: str = Field(min_length=1)

    text: str = Field(min_length=1)

    source_id: str | None = None
    source_name: str | None = None

    document_id: str | None = None
    document_key: str | None = None
    
    version_id: str | None = None
    version_key: str | None = None
    version_label: str | None = None
    revision_date: date | None = None

    published_at: datetime | None = None
    effective_from: date | None = None
    effective_to: date | None = None

    page_numbers: list[int] = Field(default_factory=list)
    section: str | None = None

    # Position of this passage in the retrieval results.
    rank: int = Field(ge=1)

    # Optional relevance score returned by the retriever.
    score: float | None = None

    metadata: dict[str, Any] = Field(default_factory=dict)


class Citation(BaseModel):
    """
    A citation included in the generated answer.

    Each citation must refer to a returned context.
    """

    model_config = ConfigDict(extra="forbid")

    citation_id: str = Field(min_length=1)
    context_id: str = Field(min_length=1)

    quote: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class RAGResponse(BaseModel):
    """
    Standardized output returned by a connected RAG system.
    """

    model_config = ConfigDict(extra="forbid")

    answer: str = ""

    retrieved_contexts: list[RetrievedContext] = Field(
        default_factory=list
    )

    citations: list[Citation] = Field(default_factory=list)

    metadata: dict[str, Any] = Field(default_factory=dict)
