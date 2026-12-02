from uuid import UUID

from sqlalchemy.orm import Session

from app.services.retrieval import retrieve_chunks
from app.services.keyword_retrieval import retrieve_keyword_chunks


DEFAULT_RRF_K = 60
CANDIDATE_MULTIPLIER = 2


def retrieve_hybrid_chunks(
    db: Session,
    query: str,
    version_id: UUID | None = None,
    limit: int = 5,
    version_ids: list[UUID] | None = None,
    rrf_k: int = DEFAULT_RRF_K,
) -> list[dict]:
    """
    Retrieve chunks using vector and keyword search,
    then combine their rankings using Reciprocal Rank Fusion.
    """

    if limit < 1:
        raise ValueError("limit must be at least 1")

    if rrf_k < 1:
        raise ValueError("rrf_k must be at least 1")

    if version_id is not None and version_ids is not None:
        raise ValueError("Provide version_id or version_ids, not both.")

    # Retrieve a larger candidate pool from both systems.
    candidate_limit = limit * CANDIDATE_MULTIPLIER

    vector_results = retrieve_chunks(
        db=db,
        query=query,
        version_id=version_id,
        version_ids=version_ids,
        limit=candidate_limit,
    )

    keyword_results = retrieve_keyword_chunks(
        db=db,
        query=query,
        version_id=version_id,
        version_ids=version_ids,
        limit=candidate_limit,
    )

    # Store unique chunks using their database IDs.
    fused_results = {}

    retrieval_lists = [
        ("vector", vector_results),
        ("keyword", keyword_results),
    ]

    for method, results in retrieval_lists:
        for rank, item in enumerate(results, start=1):

            chunk_id = str(item["chunk"].id)

            if chunk_id not in fused_results:
                fused_results[chunk_id] = {
                    **item,
                    "rrf_score": 0.0,
                    "vector_rank": None,
                    "keyword_rank": None,
                    "vector_distance": None,
                    "keyword_score": None,
                }

            fused_item = fused_results[chunk_id]

            # Reciprocal Rank Fusion contribution.
            fused_item["rrf_score"] += 1.0 / (rrf_k + rank)

            fused_item[f"{method}_rank"] = rank

            if method == "vector":
                fused_item["vector_distance"] = item.get("distance")
                fused_item["distance"] = item.get("distance")

            else:
                fused_item["keyword_score"] = item.get("score")

    # Expose RRF score through the common score field.
    results = list(fused_results.values())

    for item in results:
        item["score"] = item["rrf_score"]

    # Sort by combined score, then by best individual rank.
    results.sort(
        key=lambda item: (
            -item["rrf_score"],
            min(
                rank
                for rank in (
                    item["vector_rank"],
                    item["keyword_rank"],
                )
                if rank is not None
            ),
            str(item["chunk"].id),
        )
    )

    return results[:limit]
