import re

from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models import Document, DocumentChunk, DocumentVersion


def retrieve_keyword_chunks(
    db: Session,
    query: str,
    version_id: UUID | None = None,
    limit: int = 5,
    version_ids: list[UUID] | None = None,
) -> list[dict]:
    """
    Retrieve document chunks using PostgreSQL full-text search.

    Higher ts_rank_cd scores indicate stronger keyword relevance.
    """

    if limit < 1:
        raise ValueError("limit must be at least 1")

    if version_id is not None and version_ids is not None:
        raise ValueError("Provide version_id or version_ids, not both.")

    # Convert document content into PostgreSQL search vectors.
    search_vector = func.to_tsvector(
        "english",
        DocumentChunk.content,
    )

    # Convert the user query into a PostgreSQL search query.
    tokens = list(dict.fromkeys(
        re.findall(r"[a-zA-Z0-9]+", query.lower())
    ))
    
    tokens = [
        token for token in tokens
        if len(token) >= 3
    ]
    
    if not tokens:
        return []
    
    or_query = " | ".join(tokens)
    
    search_query = func.to_tsquery(
        "english",
        or_query,
    )

    # Rank matching chunks.
    rank = func.ts_rank_cd(
        search_vector,
        search_query,
    ).label("score")

    statement = (
        select(
            DocumentChunk,
            Document,
            DocumentVersion,
            rank,
        )
        .join(
            DocumentVersion,
            DocumentChunk.version_id == DocumentVersion.id,
        )
        .join(
            Document,
            DocumentVersion.document_id == Document.id,
        )
        .where(
            search_vector.op("@@")(search_query)
        )
        .order_by(
            rank.desc(),
            DocumentChunk.id.asc(),               
        )
        .limit(limit)
    )

    # Apply the same version restrictions as vector retrieval.
    if version_id is not None:
        statement = statement.where(DocumentVersion.id == version_id)

    elif version_ids is not None:
        if not version_ids:
            return []

        statement = statement.where(DocumentVersion.id.in_(version_ids))

    rows = db.execute(statement).all()

    return [
        {
            "chunk": chunk,
            "document": document,
            "version": version,
            "score": float(score),
            "distance": None,
        }
        for chunk, document, version, score in rows
    ]
