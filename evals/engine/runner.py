import json
import re
import time
import unicodedata
from collections import defaultdict
from datetime import date
from pathlib import Path

from evals.adapters.base import RAGAdapter
from evals.schemas.rag import RAGRequest


def normalize_text(value: str) -> str:
    """Normalize text for evidence quote matching."""
    value = unicodedata.normalize("NFKC", value).casefold()
    return re.sub(r"[^\w]+", " ", value).strip()


def match_chunk_to_evidence(
    context,
    evidence_by_version: dict,
) -> tuple[list[str], list[str], list[str]]:
    """
    Match a standardized retrieved context against annotated evidence.

    Returns:
        Content-matched evidence IDs.
        Evidence IDs with verified section and page.
        Evidence IDs with section or page mismatches.
    """
    version_key = context.version_key

    if version_key is None:
        return [], [], []

    content = normalize_text(context.text)

    section_values = context.metadata.get("section_path") or []

    if not section_values and context.section:
        section_values = [context.section]

    if not isinstance(section_values, list):
        section_values = [section_values]

    section_text = normalize_text(
        " ".join(str(value) for value in section_values)
    )

    page_set = {
        str(value) for value in (context.page_numbers or [])
    }

    content_match_ids = []
    metadata_verified_ids = []
    metadata_mismatch_ids = []

    for evidence in evidence_by_version.get(version_key, []):
        quote = normalize_text(evidence["quote"])

        if not quote or quote not in content:
            continue

        evidence_id = evidence["evidence_id"]
        content_match_ids.append(evidence_id)

        expected_section = normalize_text(evidence["section"])

        section_matches = (
            expected_section in content
            or expected_section in section_text
            if expected_section
            else False
        )

        page_matches = str(evidence["page_number"]) in page_set

        if section_matches and page_matches:
            metadata_verified_ids.append(evidence_id)
        else:
            metadata_mismatch_ids.append(evidence_id)

    return (
        content_match_ids,
        metadata_verified_ids,
        metadata_mismatch_ids,
    )


def rounded(value, digits: int = 6):
    """Return a rounded numeric value, preserving None."""
    return round(float(value), digits) if value is not None else None


def run_benchmark(
    adapter: RAGAdapter,
    cases: list[dict],
    evidence: list[dict],
    output_path: Path,
    *,
    run_id: str,
    system_metadata: dict | None = None,
) -> Path:
    """
    Execute a benchmark through any adapter implementing RAGAdapter.

    This module has no dependency on a particular database or RAG
    application. Application-specific initialization belongs outside
    this function.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    system_info = dict(system_metadata or {})
    system_info.setdefault("retrieval_only", False)

    retrieval_only = system_info["retrieval_only"]

    evidence_by_version = defaultdict(list)

    for item in evidence:
        evidence_by_version[item["version_key"]].append(item)

    print(f"Benchmark cases selected: {len(cases)}")

    with output_path.open("w", encoding="utf-8") as output:
        for case_number, case in enumerate(cases, start=1):
            case_id = case["case_id"]
            question = case["question"]

            print(
                f"[{case_number}/{len(cases)}] "
                f"Running {case_id}..."
            )

            total_start = time.perf_counter()

            response = adapter.query(
                RAGRequest(
                    case_id=case_id,
                    question=question,
                    as_of_date=date.fromisoformat(case["as_of_date"]),
                )
            )

            response_timing = response.metadata.get("timing_ms", {})

            retrieval_ms = response_timing.get("retrieval")
            generation_ms = response_timing.get("generation")

            retrieved_chunks = []
            retrieved_evidence_ids = []

            for context in response.retrieved_contexts:
                (
                    matched_ids,
                    metadata_verified_ids,
                    metadata_mismatch_ids,
                ) = match_chunk_to_evidence(
                    context,
                    evidence_by_version,
                )

                retrieved_evidence_ids.extend(matched_ids)

                section_path = (
                    context.metadata.get("section_path") or []
                )

                if not section_path and context.section:
                    section_path = [context.section]

                if not isinstance(section_path, list):
                    section_path = [section_path]

                distance = context.metadata.get("distance")
                keyword_score = context.metadata.get("keyword_score")
                phrase_score = context.metadata.get("phrase_score")

                phrase_breakdown = (
                    context.metadata.get("phrase_score_breakdown") or {}
                )

                revision_date = (
                    context.revision_date.isoformat()
                    if context.revision_date
                    else None
                )

                retrieved_chunks.append({
                    "rank": context.rank,
                    "chunk_id": context.context_id,
                    "document_title": context.source_name,
                    "source_version_id": context.version_id,
                    "document_key": context.document_key,
                    "version_key": context.version_key,
                    "version_label": context.version_label,
                    "revision_date": revision_date,
                    "pages": context.page_numbers,
                    "section": section_path,
                    "retrieval_score": rounded(context.score),
                    "keyword_score": rounded(keyword_score),
                    "phrase_score": rounded(phrase_score),
                    "phrase_score_breakdown": {
                        phrase: rounded(score)
                        for phrase, score in phrase_breakdown.items()
                    },
                    "cosine_distance": rounded(distance),
                    "matched_evidence_ids": matched_ids,
                    "metadata_verified_evidence_ids": (
                        metadata_verified_ids
                    ),
                    "metadata_mismatch_evidence_ids": (
                        metadata_mismatch_ids
                    ),
                    "content": context.text,
                })

            answer_status = response.metadata.get(
                "generation_status",
                (
                    "skipped_retrieval_only"
                    if retrieval_only
                    else "generated"
                ),
            )

            answer = (
                None
                if answer_status in {
                    "skipped_retrieval_only",
                    "generation_failed",
                }
                else response.answer
            )

            generation_error = response.metadata.get("error")

            if (
                generation_ms is None
                and not retrieval_only
                and answer_status == "abstained_no_retrieved_chunks"
            ):
                generation_ms = 0.0

            if generation_error:
                print(f"  Generation failed: {generation_error}")
                provider_error = response.metadata.get("provider_error") or {}
                if provider_error:
                    print(
                        "  Provider diagnostics: "
                        f"category={provider_error.get('category')}, "
                        f"HTTP={provider_error.get('http_status_code')}, "
                        f"suggested_wait={provider_error.get('suggested_retry_delay_seconds')}s"
                    )

            total_ms = (
                time.perf_counter() - total_start
            ) * 1000

            retrieved_evidence_ids = list(
                dict.fromkeys(retrieved_evidence_ids)
            )

            gold_ids = set(case.get("gold_evidence_ids", []))
            stale_ids = set(case.get("stale_evidence_ids", []))
            retrieved_ids = set(retrieved_evidence_ids)

            result = {
                "run_id": run_id,
                "case": case.copy(),
                "system": system_info,
                "retrieval": {
                    "retrieved_chunks": retrieved_chunks,
                    "retrieved_evidence_ids": retrieved_evidence_ids,
                    "gold_evidence_found": bool(
                        gold_ids & retrieved_ids
                    ),
                    "stale_evidence_found": bool(
                        stale_ids & retrieved_ids
                    ),
                },
                "generation": {
                    "status": answer_status,
                    "answer": answer,
                    "citations": [
                        citation.model_dump(mode="json")
                        for citation in response.citations
                    ],
                    "provider": response.metadata.get("provider"),
                    "model": response.metadata.get("model"),
                    "finish_reason": response.metadata.get(
                        "finish_reason"
                    ),
                    "provider_attempts": response.metadata.get(
                        "provider_attempts", []
                    ),
                    "provider_request_attempts": response.metadata.get(
                        "provider_request_attempts"
                    ),
                    "provider_retry_policy": response.metadata.get(
                        "provider_retry_policy"
                    ),
                    "provider_error": response.metadata.get("provider_error"),
                    "error": generation_error,
                    "prompt_token_count": response.metadata.get("prompt_token_count"),
                    "candidates_token_count": response.metadata.get("candidates_token_count"),
                    "thoughts_token_count": response.metadata.get("thoughts_token_count"),
                    "total_token_count": response.metadata.get("total_token_count"),                    
                },
                "timing_ms": {
                    "retrieval": rounded(retrieval_ms, 2),
                    "generation": rounded(generation_ms, 2),
                    "total": round(total_ms, 2),
                },
            }

            output.write(
                json.dumps(result, ensure_ascii=False) + "\n"
            )
            output.flush()

            print(f"  Retrieved chunks: {len(retrieved_chunks)}")
            print(f"  Answer status: {answer_status}")
            print(
                "  Gold evidence found: "
                f"{bool(gold_ids & retrieved_ids)}"
            )
            print(
                "  Stale evidence found: "
                f"{bool(stale_ids & retrieved_ids)}"
            )
            print(f"  Total time: {total_ms:.2f} ms\n")

    print("========== BENCHMARK COMPLETE ==========")
    print(f"Results saved to: {output_path}")
    print("========================================")

    return output_path
