import re
from uuid import UUID

from sqlalchemy import func, select, literal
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
    Extract adjacent meaningful word pairs.

    Preserve possessive forms for PostgreSQL positional matching,
    while also generating a normalized alternative.

    Examples:
        farmer's family -> farmer's family, farmer family
        four-month period -> 4 month, month period
    """

    # Normalize curly apostrophes.
    query = query.replace("’", "'")

    # Preserve possessive suffixes during tokenization.
    tokens = re.findall(
        r"[a-zA-Z0-9]+(?:'s)?",
        query.lower(),
    )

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

        # Generate a normalized phrase by removing possessive suffixes.
        normalized_left = (
            left[:-2] if left.endswith("'s") else left
        )
        normalized_right = (
            right[:-2] if right.endswith("'s") else right
        )

        candidates = []
        
        # Preserve the original possessive phrase when it starts the pair.
        if left.endswith("'s"):
            candidates.append(f"{left} {normalized_right}")
        
        # Also retain the normalized alternative.
        candidates.append(f"{normalized_left} {normalized_right}")

        for phrase in candidates:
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
    
    phrase_score_columns = []
    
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
        
        phrase_score_columns = [
            score.label(f"phrase_component_{index}")
            for index, score in enumerate(phrase_scores)
        ]

    else:
        phrase_rank = literal(0.0)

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
            *phrase_score_columns,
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

    results = []

    for row in rows:
        (
            chunk,
            document,
            version,
            score,
            base_score,
            phrase_score,
            *individual_phrase_scores,
        ) = row
    
        results.append({
            "chunk": chunk,
            "document": document,
            "version": version,
            "score": float(score),
            "keyword_score": float(base_score),
            "phrase_score": float(phrase_score),
            "phrase_score_breakdown": {
                phrase: float(component_score)
                for phrase, component_score in zip(
                    phrase_queries,
                    individual_phrase_scores,
                )
            },
    
            "distance": None,
        })
    
    return results