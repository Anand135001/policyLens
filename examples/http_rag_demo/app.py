"""A deterministic, independent HTTP RAG service for the PolicyLens demo.

Run from the repository root:
    uv run uvicorn examples.http_rag_demo.app:app --host 127.0.0.1 --port 8010

Set POLICYLENS_DEMO_STALE_MODE=1 to deliberately return the 2024 revision
for 2025 questions and demonstrate temporal-reliability detection.
"""

from __future__ import annotations

import os
from datetime import date
from time import perf_counter, sleep
from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field


class QueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    case_id: str | None = None
    question: str = Field(min_length=1)
    as_of_date: date | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


app = FastAPI(
    title="Demo External RAG API",
    description="A deterministic RAG service implementing the PolicyLens HTTP response contract.",
    version="0.1.0",
)

ABSTENTION = (
    "I couldn't find sufficient evidence in the supplied handbook to answer this question."
)


def _query_delay_seconds() -> float:
    """Read a bounded delay used only for worker crash-recovery demonstrations."""
    try:
        value = float(os.getenv("POLICYLENS_DEMO_QUERY_DELAY_SECONDS", "0"))
    except ValueError:
        return 0.0
    return max(0.0, min(value, 30.0))

CHUNKS = {
    "2024": {
        "context_id": "handbook-2024-annual-leave",
        "text": "Full-time employees receive 20 days of paid annual leave each calendar year.",
        "version_key": "demo_handbook_2024",
        "version_label": "2024 edition",
        "revision_date": "2024-01-01",
    },
    "2025": {
        "context_id": "handbook-2025-annual-leave",
        "text": "Full-time employees receive 22 days of paid annual leave each calendar year.",
        "version_key": "demo_handbook_2025",
        "version_label": "2025 edition",
        "revision_date": "2025-01-01",
    },
}


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "demo-external-rag"}


@app.post("/query")
def query(payload: QueryRequest) -> dict[str, Any]:
    delay_seconds = _query_delay_seconds()
    if delay_seconds:
        print(
            f"Crash-recovery test delay: {delay_seconds:.1f}s "
            f"(case_id={payload.case_id or 'unknown'})",
            flush=True,
        )
        sleep(delay_seconds)

    retrieval_started = perf_counter()
    question = payload.question.casefold()
    options = payload.metadata.get("policylens", {})
    if not isinstance(options, dict):
        options = {}

    retrieved: list[dict[str, Any]] = []
    if "annual leave" in question or "leave days" in question:
        as_of = payload.as_of_date or date.today()
        force_stale = os.getenv("POLICYLENS_DEMO_STALE_MODE", "0").casefold() in {
            "1",
            "true",
            "yes",
        }
        revision = "2024" if force_stale or as_of < date(2025, 1, 1) else "2025"
        chunk = CHUNKS[revision]
        retrieved.append(
            {
                "context_id": chunk["context_id"],
                "text": chunk["text"],
                "source_id": "demo_employee_handbook",
                "source_name": "Demo Employee Handbook",
                "document_key": "demo_employee_handbook",
                "version_key": chunk["version_key"],
                "version_label": chunk["version_label"],
                "revision_date": chunk["revision_date"],
                "page_numbers": [4],
                "section": "Annual Leave",
                "rank": 1,
                "score": 0.94,
                "metadata": {"retrieval_backend": "demo_keyword_retriever"},
            }
        )

    retrieval_ms = (perf_counter() - retrieval_started) * 1000
    retrieval_only = bool(options.get("retrieval_only", False))
    generation_started = perf_counter()
    citations: list[dict[str, str]] = []
    answer = ""

    if not retrieved:
        answer = "" if retrieval_only else ABSTENTION
        generation_status = (
            "skipped_retrieval_only"
            if retrieval_only
            else "abstained_no_retrieved_chunks"
        )
        generation_ms = None if retrieval_only else 0.0
    elif retrieval_only:
        generation_status = "skipped_retrieval_only"
        generation_ms = None
    else:
        answer = retrieved[0]["text"] + " [S1]"
        citations = [
            {"citation_id": "S1", "context_id": retrieved[0]["context_id"]}
        ]
        generation_status = "generated"
        generation_ms = (perf_counter() - generation_started) * 1000

    return {
        "answer": answer,
        "retrieved_contexts": retrieved,
        "citations": citations,
        "metadata": {
            "adapter": "external_demo_api",
            "generation_status": generation_status,
            "retrieval_method": "demo_keyword_retriever",
            "provider": "deterministic_demo" if generation_status == "generated" else None,
            "model": "deterministic-demo-v1" if generation_status == "generated" else None,
            "finish_reason": "stop" if generation_status == "generated" else None,
            "timing_ms": {
                "retrieval": round(retrieval_ms, 3),
                "generation": (
                    round(generation_ms, 3) if generation_ms is not None else None
                ),
            },
        },
    }
