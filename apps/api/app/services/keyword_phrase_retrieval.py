import re
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models import Document, DocumentChunk, DocumentVersion


DEFAULT_PHRASE_WEIGHT = 5.0

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by",
    "can", "do", "does", "for", "from", "how", "in",
    "is", "it", "of", "on", "or", "that", "the", "their",
    "this", "to", "under", "was", "were", "what", "which",
    "who", "with", "would", "during", "until", "should",
    "must", "could", "has", "have", "had", "does",
}

NUMBER_NORMALIZATION = {
    "four": "4",
}


def build_phrase_pairs(query: str) -> list[str]:
    """
    Extract adjacent meaningful word pairs from a question.

    Examples:
        farmer's family -> farmer family
        four-month period -> 4 month, month period
    """

    # Remove possessive suffixes before tokenization.
    query = re.sub(
        r"(?i)(?<=\w)[’']s\b",
        "",
        query,
    )

    tokens = re.findall(r"[a-zA-Z0-9]+", query.lower())

    tokens = [
        NUMBER_NORMALIZATION.get(token, token)
        for token in tokens
    ]

    phrases = []

    for left, right in zip(tokens, tokens[1:]):

        if left in STOPWORDS or right in STOPWORDS:
            continue

        if len(left) < 3 and not left.isdigit():
            continue

        if len(right) < 3 and not right.isdigit():
            continue

        phrase = f"{left} {right}"

        if phrase not in phrases:
            phrases.append(phrase)

    return phrases


def retrieve_keyword_phrase_chunks(
    db: Session,
    query: str,
    version_id: UUID | None = None,
    limit: int = 5,
    version_ids: list[UUID] | None = None,
    phrase_weight: float = DEFAULT_PHRASE_WEIGHT,
) -> list[dict]:
    """
    Retrieve chunks using PostgreSQL full-text search
    with an additional phrase-relevance ranking signal.

    Final score =
        keyword_score + phrase_weight * phrase_score
    """

    if limit < 1:
        raise ValueError("limit must be at least 1")

    if phrase_weight < 0:
        raise ValueError("phrase_weight cannot be negative")

    if version_id is not None and version_ids is not None:
        raise ValueError(
            "Provide version_id or version_ids, not both."
        )

    # Build the searchable document representation.
    search_vector = func.to_tsvector(
        "english",
        DocumentChunk.content,
    )

    # Preserve the existing OR-based keyword retrieval.
    tokens = list(dict.fromkeys(
        re.findall(r"[a-zA-Z0-9]+", query.lower())
    ))

    tokens = [
        token for token in tokens
        if len(token) >= 3
    ]

    if not tokens:
        return []

    search_query = func.to_tsquery(
        "english",
        " | ".join(tokens),
    )

    # Base keyword relevance.
    keyword_rank = func.ts_rank_cd(
        search_vector,
        search_query,
    )

    # Additional relevance from adjacent query phrases.
    phrase_queries = build_phrase_pairs(query)

    if phrase_queries:
        phrase_scores = [
            func.ts_rank_cd(
                search_vector,
                func.phraseto_tsquery(
                    "english",
                    phrase,
                ),
            )
            for phrase in phrase_queries
        ]

        phrase_rank = sum(phrase_scores)

    else:
        phrase_rank = 0.0

    # Combine both ranking signals.
    combined_rank = (
        keyword_rank + phrase_weight * phrase_rank
    ).label("score")

    statement = (
        select(
            DocumentChunk,
            Document,
            DocumentVersion,
            combined_rank,
            keyword_rank.label("keyword_score"),
            phrase_rank.label("phrase_score"),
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
    )

    # Preserve document-version restrictions.
    if version_id is not None:
        statement = statement.where(
            DocumentVersion.id == version_id
        )

    elif version_ids is not None:
        if not version_ids:
            return []

        statement = statement.where(
            DocumentVersion.id.in_(version_ids)
        )

    statement = (
        statement
        .order_by(
            combined_rank.desc(),
            keyword_rank.desc(),
            DocumentChunk.id.asc(),
        )
        .limit(limit)
    )

    rows = db.execute(statement).all()

    return [
        {
            "chunk": chunk,
            "document": document,
            "version": version,
            "score": float(score),
            "keyword_score": float(base_score),
            "phrase_score": float(phrase_score),
            "distance": None,
        }
        for (
            chunk,
            document,
            version,
            score,
            base_score,
            phrase_score,
        ) in rows
    ]
