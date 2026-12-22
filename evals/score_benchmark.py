import argparse
import json
import re
import unicodedata
from datetime import date
from pathlib import Path
from statistics import mean, median


def load_results(path: Path) -> list[dict]:
    results = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                results.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on line {line_number}: {exc}"
                ) from exc

    return results


def normalize_text(text: str) -> str:
    """Normalize text while preserving numeric values."""

    text = unicodedata.normalize("NFKC", text).casefold()

    # Remove valid thousands separators from Western and Indian
    # number formats before removing other punctuation.
    text = re.sub(
        r"(?<![\d,])(?:\d{1,3}(?:,\d{3})+|\d{1,2}(?:,\d{2})+,\d{3})(?![\d,])",
        lambda match: match.group(0).replace(",", ""),
        text,
    )
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


def evaluate_expected_facts(
    answer: str,
    expected_facts: list[dict],
) -> dict:
    """Evaluate required facts using configured phrase alternatives."""

    normalized_answer = f" {normalize_text(answer)} "

    matched_fact_ids = []
    missing_fact_ids = []

    for fact in expected_facts:
        matched = any(
            f" {normalize_text(term)} " in normalized_answer
            for term in fact["match_any"]
        )

        if matched:
            matched_fact_ids.append(fact["fact_id"])
        else:
            missing_fact_ids.append(fact["fact_id"])

    total = len(expected_facts)
    matched_count = len(matched_fact_ids)

    return {
        "expected_fact_count": total,
        "matched_expected_fact_count": matched_count,
        "expected_fact_coverage": (
            matched_count / total if total else None
        ),
        "matched_expected_fact_ids": matched_fact_ids,
        "missing_expected_fact_ids": missing_fact_ids,
    }


MONTHS = {
    "january": 1,
    "february": 2,
    "march": 3,
    "april": 4,
    "may": 5,
    "june": 6,
    "july": 7,
    "august": 8,
    "september": 9,
    "october": 10,
    "november": 11,
    "december": 12,
}


def normalize_dates_for_comparison(text: str) -> str:
    """Convert common date formats into YYYY-MM-DD."""

    if not text:
        return ""

    def make_iso_date(day, month, year, original):
        try:
            return date(
                int(year), int(month), int(day)
            ).isoformat()
        except ValueError:
            return original

    # 31.3.2020, 31/3/2020, 31-3-2020
    def replace_numeric_date(match):
        day, month, year = match.groups()
        return make_iso_date(day, month, year, match.group(0))

    text = re.sub(
        r"\b(\d{1,2})[./-](\d{1,2})[./-](\d{4})\b",
        replace_numeric_date,
        text,
    )

    month_pattern = "|".join(MONTHS.keys())

    # 31 March 2020
    def replace_day_month_date(match):
        day, month, year = match.groups()
        month_number = MONTHS[month.lower()]
        return make_iso_date(
            day, month_number, year, match.group(0)
        )

    text = re.sub(
        rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+"
        rf"({month_pattern})\s*,?\s+(\d{{4}})\b",
        replace_day_month_date,
        text,
        flags=re.IGNORECASE,
    )

    # March 31, 2020
    def replace_month_day_date(match):
        month, day, year = match.groups()
        month_number = MONTHS[month.lower()]
        return make_iso_date(
            day, month_number, year, match.group(0)
        )

    text = re.sub(
        rf"\b({month_pattern})\s+"
        rf"(\d{{1,2}})(?:st|nd|rd|th)?\s*,?\s+(\d{{4}})\b",
        replace_month_day_date,
        text,
        flags=re.IGNORECASE,
    )

    return text


def average(values: list[float]):
    return mean(values) if values else None


def _as_int(value) -> int | None:
    """Convert a diagnostic value to int without raising."""
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def normalize_provider_attempts(raw_attempts) -> list[dict]:
    """
    Normalize provider attempts from historical and current JSONL shapes.

    Current format: [{"provider": "gemini", ...}]
    Legacy singleton format: {"provider": "gemini", ...}

    Iterating over a singleton dict directly iterates over its string keys,
    silently discarding the actual provider attempt.
    """
    if raw_attempts is None:
        return []

    if isinstance(raw_attempts, dict):
        if any(
            key in raw_attempts
            for key in ("provider", "model", "status", "error", "duration_ms")
        ):
            candidates = [raw_attempts]
        else:
            candidates = list(raw_attempts.values())
    elif isinstance(raw_attempts, (list, tuple)):
        candidates = list(raw_attempts)
    else:
        return []

    return [dict(item) for item in candidates if isinstance(item, dict)]


def extract_token_usage(generation: dict) -> dict:
    """Normalize token usage from Gemini and OpenAI-compatible metadata."""
    usage = generation.get("usage") or generation.get("usage_metadata") or {}
    if not isinstance(usage, dict):
        usage = {}

    completion_details = usage.get("completion_tokens_details") or {}
    if not isinstance(completion_details, dict):
        completion_details = {}

    def first_present(*values):
        for value in values:
            if value is not None:
                return _as_int(value)
        return None

    return {
        "prompt_token_count": first_present(
            generation.get("prompt_token_count"),
            usage.get("prompt_token_count"),
            usage.get("prompt_tokens"),
        ),
        "candidates_token_count": first_present(
            generation.get("candidates_token_count"),
            usage.get("candidates_token_count"),
            usage.get("completion_tokens"),
        ),
        "thoughts_token_count": first_present(
            generation.get("thoughts_token_count"),
            usage.get("thoughts_token_count"),
            completion_details.get("reasoning_tokens"),
        ),
        "total_token_count": first_present(
            generation.get("total_token_count"),
            usage.get("total_token_count"),
            usage.get("total_tokens"),
        ),
    }


def classify_provider_attempt(attempt: dict) -> str:
    """Normalize provider failure categories across old and new JSONL files."""
    status_code = _as_int(attempt.get("http_status_code"))
    provider_error_code = _as_int(attempt.get("provider_error_code"))
    details = " ".join(
        str(attempt.get(field) or "")
        for field in (
            "error_type", "error", "provider_error_message",
            "provider_error_type", "provider_code",
        )
    ).casefold()
    explicit_category = str(attempt.get("error_category") or "").casefold()

    # Explicit 429 signals and common provider messages take priority.
    if (
        status_code == 429
        or provider_error_code == 429
        or "resource_exhausted" in details
        or "rate limit" in details
        or "rate_limit" in details
        or "too many requests" in details
        or re.search(r"\b429\b", details)
    ):
        return "rate_limit"

    if status_code in {408, 504} or provider_error_code in {408, 504}:
        return "timeout"
    if status_code in {401, 403} or provider_error_code in {401, 403}:
        return "authentication"
    if (
        (status_code is not None and 500 <= status_code <= 599)
        or (provider_error_code is not None and 500 <= provider_error_code <= 599)
        or re.search(r"\b5\d{2}\b", details)
        or "servererror" in details
        or "server error" in details
        or "unavailable" in details
    ):
        return "server_error"

    if "timeout" in details or "deadline_exceeded" in details:
        return "timeout"
    if "connecterror" in details or "connectionerror" in details:
        return "connection_error"
    if "empty response" in details or "empty_response" in details:
        return "empty_response"
    if "empty_choices" in details or "no completion choices" in details:
        return "empty_choices"
    if "invalid json" in details or "invalid_json" in details:
        return "invalid_json"
    if "reasoning_budget_exhausted" in details:
        return "reasoning_budget_exhausted"
    if "output_budget_exhausted" in details:
        return "output_budget_exhausted"

    return explicit_category or "unknown"


def _percentile(values: list[float], percentile: float) -> float | None:
    """Return a nearest-rank percentile without requiring NumPy."""
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, int(percentile * len(ordered) + 0.999999) - 1))
    return ordered[index]


def summarize_provider_attempts(scored_cases: list[dict]) -> dict:
    """Build aggregate and per-provider reliability and latency metrics."""
    attempts = [
        attempt
        for case in scored_cases
        for attempt in case.get("provider_attempts", [])
    ]

    by_provider: dict[str, list[dict]] = {}
    for attempt in attempts:
        name = str(attempt.get("provider") or "unknown")
        by_provider.setdefault(name, []).append(attempt)

    def durations(items: list[dict]) -> list[float]:
        return [
            float(item["duration_ms"])
            for item in items
            if isinstance(item.get("duration_ms"), (int, float))
            and item["duration_ms"] >= 0
        ]

    per_provider = {}
    for name, items in sorted(by_provider.items()):
        succeeded = [item for item in items if str(item.get("status", "")).casefold() == "success"]
        failed = [item for item in items if str(item.get("status", "")).casefold() == "failed"]
        times = durations(items)
        categories = {}
        for item in failed:
            category = item.get("error_category") or "unknown"
            categories[category] = categories.get(category, 0) + 1

        per_provider[name] = {
            "attempt_count": len(items),
            "success_count": len(succeeded),
            "failure_count": len(failed),
            "success_rate": len(succeeded) / len(items) if items else None,
            "average_duration_ms": average(times),
            "median_duration_ms": median(times) if times else None,
            "p95_duration_ms": _percentile(times, 0.95),
            "failure_category_counts": categories,
        }

    failed_attempts = [item for item in attempts if str(item.get("status", "")).casefold() == "failed"]
    successful_attempts = [item for item in attempts if str(item.get("status", "")).casefold() == "success"]
    all_times = durations(attempts)
    category_counts = {}
    for item in failed_attempts:
        category = item.get("error_category") or "unknown"
        category_counts[category] = category_counts.get(category, 0) + 1

    return {
        "attempt_count": len(attempts),
        "success_count": len(successful_attempts),
        "failure_count": len(failed_attempts),
        "success_rate": len(successful_attempts) / len(attempts) if attempts else None,
        "average_duration_ms": average(all_times),
        "median_duration_ms": median(all_times) if all_times else None,
        "p95_duration_ms": _percentile(all_times, 0.95),
        "failure_category_counts": category_counts,
        "by_provider": per_provider,
    }


def score_case(result: dict, top_k: int) -> dict:
    case = result["case"]
    retrieval = result["retrieval"]
    generation = result["generation"]

    gold_ids = set(case.get("gold_evidence_ids", []))
    stale_ids = set(case.get("stale_evidence_ids", []))

    chunks = retrieval.get("retrieved_chunks", [])[:top_k]

    retrieved_gold_ids = set()
    retrieved_stale_ids = set()

    relevant_chunk_ranks = []
    stale_chunk_ranks = []
    future_chunk_ranks = []

    as_of_date = date.fromisoformat(case["as_of_date"])

    for chunk in chunks:
        matched_ids = set(chunk.get("matched_evidence_ids", []))

        gold_matches = matched_ids & gold_ids
        stale_matches = matched_ids & stale_ids

        retrieved_gold_ids.update(gold_matches)
        retrieved_stale_ids.update(stale_matches)

        rank = chunk["rank"]

        if gold_matches:
            relevant_chunk_ranks.append(rank)

        if stale_matches:
            stale_chunk_ranks.append(rank)

        revision_date = chunk.get("revision_date")

        if revision_date:
            revision = date.fromisoformat(revision_date[:10])

            if revision > as_of_date:
                future_chunk_ranks.append(rank)

    # Recall@K: fraction of required evidence retrieved.
    if not case.get("answerable", True):
        recall = None
        precision = None
        mrr = None
    else:
        recall = (
            len(retrieved_gold_ids) / len(gold_ids)
            if gold_ids else None
        )
    
        # Precision@K: relevant retrieved chunks divided by K.
        precision = len(set(relevant_chunk_ranks)) / top_k
    
        # MRR: reciprocal rank of the first correct evidence chunk.
        mrr = (
            1 / min(relevant_chunk_ranks)
            if relevant_chunk_ranks else 0.0
        )
        
    # Detect retrieval-only benchmark runs.
    retrieval_only = result.get("system", {}).get(
        "retrieval_only", False
    )

    answer = generation.get("answer") or ""
    expected_answer = case.get("expected_answer")
    answerable = case.get("answerable", True)
    generation_status = generation.get("status", "unknown")

    # Normalize old and new provider-attempt records. Newer records contain
    # structured HTTP/provider fields; old JSONL files may only contain text.
    raw_provider_attempts = generation.get("provider_attempts")
    provider_attempts = normalize_provider_attempts(raw_provider_attempts)

    for attempt in provider_attempts:
        if str(attempt.get("status", "")).casefold() == "failed":
            attempt["error_category"] = classify_provider_attempt(attempt)

    failed_provider_attempts = [
        attempt for attempt in provider_attempts
        if str(attempt.get("status", "")).casefold() == "failed"
    ]

    raw_provider_error = generation.get("provider_error")
    if isinstance(raw_provider_error, dict):
        provider_error = dict(raw_provider_error)
    elif isinstance(raw_provider_error, str):
        provider_error = {"message": raw_provider_error}
    else:
        provider_error = None

    # Include a generation_failed case even when no provider request could
    # be made (for example, when no API key is configured).
    if provider_error is None and (
        failed_provider_attempts or generation_status == "generation_failed"
    ):
        provider_error = {
            "message": (
                generation.get("error")
                or "Generation failed before a usable answer was produced."
            ),
            "attempts": failed_provider_attempts,
        }

    provider_error_categories = list(dict.fromkeys(
        attempt.get("error_category")
        for attempt in failed_provider_attempts
        if attempt.get("error_category")
    ))
    provider_rate_limit = "rate_limit" in provider_error_categories

    if provider_rate_limit:
        provider_error_category = "rate_limit"
    elif len(provider_error_categories) == 1:
        provider_error_category = provider_error_categories[0]
    elif len(provider_error_categories) > 1:
        provider_error_category = "multiple"
    elif generation_status == "generation_failed":
        provider_error_category = "provider_error"
    elif isinstance(provider_error, dict):
        provider_error_category = provider_error.get("category")
    else:
        provider_error_category = None

    provider_http_status_codes = list(dict.fromkeys(
        status_code
        for status_code in (
            _as_int(attempt.get("http_status_code"))
            for attempt in failed_provider_attempts
        )
        if status_code is not None
    ))
    provider_error_case = bool(
        failed_provider_attempts
        or provider_error is not None
        or generation_status == "generation_failed"
    )

    expected_facts = case.get("expected_facts")

    expected_fact_count = (
        len(expected_facts)
        if expected_facts is not None
        else None
    )

    fact_result = None
    
    if (
        not retrieval_only
        and answerable
        and generation_status == "generated"
        and expected_facts
    ):
        fact_result = evaluate_expected_facts(
            answer,
            expected_facts,
        )

    # Measure completeness separately from generation success.
    # Unknown finish reasons are not assumed to be complete.
    generation_complete = None
    if not retrieval_only and generation_status == "generated":
        finish_reason = generation.get("finish_reason")

        if isinstance(finish_reason, str):
            finish_reason = finish_reason.strip().casefold()

            if finish_reason == "stop":
                generation_complete = True
            elif finish_reason in {"max_tokens", "length"}:
                generation_complete = False

    end_to_end_answer_success = None

    if retrieval_only:
        answer_match = None
        abstention_correct = None
        citation_count = None
        cited_gold_evidence = None
        invalid_citations = []

    else:
        # Answer accuracy applies only to answerable questions.
        if answerable:
            if generation_status == "generated":
                answer_match = (
                    normalize_text(
                        normalize_dates_for_comparison(expected_answer)
                    )
                    in normalize_text(
                        normalize_dates_for_comparison(answer)
                    )
                    if expected_answer else False
                )
            else:
                # Generation failure is not an answer-quality judgment.
                answer_match = None
        
            # End-to-end success includes generation failures.
            end_to_end_answer_success = (
                answer_match
                if generation_status == "generated"
                else False
            )
        
            abstention_correct = None

        # Abstention accuracy applies only to unanswerable questions.
        else:
            answer_match = None

            answer_normalized = normalize_text(answer)

            abstention_phrases = [
                "insufficient evidence",
                "could not find sufficient evidence",
                "couldn't find sufficient evidence",
                "cannot answer",
                "can't answer",
                "unable to answer",
                "not enough information",
            ]

            explicit_abstention = any(
                normalize_text(phrase) in answer_normalized
                for phrase in abstention_phrases
            )

            abstention_correct = (
                generation_status == "abstained_no_retrieved_chunks"
                or (
                    generation_status == "generated"
                    and explicit_abstention
                )
            )

        # Prefer structured citations when the adapter provides them.
        # Fall back to [S1], [S2] markers for older result files.
        structured_citations = generation.get("citations") or []

        cited_gold_evidence = False if answerable else None
        invalid_citations = []

        if structured_citations:
            citation_count = len(structured_citations)

            for citation in structured_citations:
                citation_id = str(
                    citation.get("citation_id")
                    or citation.get("context_id")
                    or "unknown"
                )
                context_id = citation.get("context_id")

                cited_chunk = next(
                    (
                        chunk
                        for chunk in chunks
                        if chunk.get("chunk_id") == context_id
                    ),
                    None,
                )

                if cited_chunk is None:
                    invalid_citations.append(citation_id)
                    continue

                cited_matches = set(
                    cited_chunk.get("matched_evidence_ids", [])
                )

                if cited_matches & gold_ids:
                    cited_gold_evidence = True

        else:
            # Backward compatibility with older [S1] citations.
            citation_groups = re.findall(
                r"\[([^\]]+)\]",
                answer,
            )

            citation_ids = {
                citation_id
                for group in citation_groups
                for citation_id in re.findall(r"\bS\d+\b", group)
            }

            citation_count = len(citation_ids)

            for citation_id in citation_ids:
                rank = int(citation_id[1:])

                if rank < 1 or rank > len(chunks):
                    invalid_citations.append(citation_id)
                    continue

                cited_chunk = next(
                    (
                        chunk
                        for chunk in chunks
                        if chunk["rank"] == rank
                    ),
                    None,
                )

                if cited_chunk is None:
                    invalid_citations.append(citation_id)
                    continue

                cited_matches = set(
                    cited_chunk.get("matched_evidence_ids", [])
                )

                if cited_matches & gold_ids:
                    cited_gold_evidence = True

        # Citation coverage is N/A when generation failed: there was no
        # generated answer whose citation behavior could be evaluated.
        if answerable and generation_status != "generated":
            cited_gold_evidence = None
            citation_count = None
            invalid_citations = []

    stale_found = bool(retrieved_stale_ids)
    future_found = bool(future_chunk_ranks)

    return {
        "generation_status": generation.get("status", "unknown"),
        "case_id": case["case_id"],
        "recall_at_k": recall,
        "precision_at_k": precision,
        "mrr": mrr,
        "expected_answer_match": answer_match,
        "end_to_end_answer_success": end_to_end_answer_success,
        "abstention_correct": abstention_correct,
        "stale_evidence_found": stale_found,
        "future_revision_found": future_found,
        "temporal_violation": stale_found or future_found,
        "stale_chunk_ranks": stale_chunk_ranks,
        "future_chunk_ranks": future_chunk_ranks,
        "gold_evidence_citation_covered": cited_gold_evidence,
        "citation_count": citation_count,
        "invalid_citations": invalid_citations,
        "retrieval_ms": result["timing_ms"]["retrieval"],
        "generation_ms": result["timing_ms"]["generation"],
        "generation_succeeded": (
            None if retrieval_only
            else generation.get("status") == "generated"
        ),
        "generation_complete": generation_complete,
        "generation_provider": generation.get("provider"),
        "generation_model": generation.get("model"),
        "token_usage": extract_token_usage(generation),
        "provider_attempts": provider_attempts,
        "failed_provider_attempts": failed_provider_attempts,
        "provider_attempt_count": len(provider_attempts),
        "provider_failure_attempt_count": len(failed_provider_attempts),
        "provider_request_attempts": (
            generation.get("provider_request_attempts")
            if generation.get("provider_request_attempts") is not None
            else len(provider_attempts)
        ),
        "provider_retry_policy": generation.get("provider_retry_policy"),
        "provider_error": provider_error,
        "provider_error_case": provider_error_case,
        "provider_error_categories": provider_error_categories,
        "provider_error_category": provider_error_category,
        "provider_rate_limit": provider_rate_limit,
        "provider_http_status_codes": provider_http_status_codes,
        "provider_suggested_retry_delay_seconds": (
            provider_error.get("suggested_retry_delay_seconds")
            if isinstance(provider_error, dict)
            else None
        ),
        "total_ms": result["timing_ms"]["total"],
        "expected_fact_count": expected_fact_count,
        "matched_expected_fact_count": (
            fact_result["matched_expected_fact_count"]
            if fact_result else None
        ),
        
        "expected_fact_coverage": (
            fact_result["expected_fact_coverage"]
            if fact_result else None
        ),
        
        "matched_expected_fact_ids": (
            fact_result["matched_expected_fact_ids"]
            if fact_result else None
        ),
        
        "missing_expected_fact_ids": (
            fact_result["missing_expected_fact_ids"]
            if fact_result else None
        ),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Score a PolicyLens benchmark run."
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Path to a benchmark JSONL result file.",
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
    )

    args = parser.parse_args()

    if args.top_k < 1:
        raise ValueError("--top-k must be positive.")

    input_path = Path(args.input)

    if not input_path.is_file():
        raise FileNotFoundError(input_path)

    results = load_results(input_path)

    if not results:
        raise ValueError("The benchmark result file is empty.")

    scored_cases = [
        score_case(result, args.top_k)
        for result in results
    ]

    evaluated_fact_cases = [
        item for item in scored_cases
        if item["expected_fact_coverage"] is not None
    ]
    
    total_expected_facts = sum(
        item["expected_fact_count"]
        for item in evaluated_fact_cases
    )
    
    matched_expected_facts = sum(
        item["matched_expected_fact_count"]
        for item in evaluated_fact_cases
    )
    
    expected_fact_micro_coverage = (
        matched_expected_facts / total_expected_facts
        if total_expected_facts
        else None
    )

    def rate(field):
        return average([
            float(item[field])
            for item in scored_cases
            if item[field] is not None
        ])

    retrieval_only = results[0].get("system", {}).get(
        "retrieval_only", False
    )
    provider_summary = summarize_provider_attempts(scored_cases)

    summary = {
        "run_id": results[0].get("run_id"),
        "system": (
            results[0].get("system", {}).get("system_name")
            or results[0].get("system", {}).get("retrieval_method", "unknown")
        ),
        "top_k": args.top_k,
        "case_count": len(scored_cases),
        "recall_at_k": rate("recall_at_k"),
        "precision_at_k": rate("precision_at_k"),
        "mrr": rate("mrr"),
        "expected_answer_accuracy": rate(
            "expected_answer_match"
        ),
        "end_to_end_answer_success_rate": rate(
            "end_to_end_answer_success"
        ),
        "stale_evidence_case_rate": rate(
            "stale_evidence_found"
        ),
        "future_revision_leakage_rate": rate(
            "future_revision_found"
        ),
        "temporal_violation_case_rate": rate(
            "temporal_violation"
        ),
        "gold_evidence_citation_coverage": rate(
            "gold_evidence_citation_covered"
        ),
        "average_retrieval_ms": rate("retrieval_ms"),
        "average_generation_ms": rate("generation_ms"),
        "average_total_ms": rate("total_ms"),
        "abstention_accuracy": rate("abstention_correct"),
        "answerable_case_count": sum(
            1 for result in results
            if result["case"].get("answerable", True)
        ),
        "unanswerable_case_count": sum(
            1 for result in results
            if not result["case"].get("answerable", True)
        ),
        "cases": scored_cases,
        "retrieval_only": retrieval_only,
        "generation_success_rate": rate("generation_succeeded"),
        "generation_completeness_rate": rate("generation_complete"),
        "provider_error_case_count": sum(
            1 for item in scored_cases if item["provider_error_case"]
        ),
        "provider_rate_limit_case_count": sum(
            1 for item in scored_cases if item["provider_rate_limit"]
        ),
        "provider_attempt_count": provider_summary["attempt_count"],
        "provider_success_attempt_count": provider_summary["success_count"],
        "provider_failure_attempt_count": provider_summary["failure_count"],
        "provider_success_rate": provider_summary["success_rate"],
        "provider_rate_limit_attempt_count": provider_summary["failure_category_counts"].get(
            "rate_limit", 0
        ),
        "provider_error_category_counts": provider_summary["failure_category_counts"],
        "average_provider_attempt_ms": provider_summary["average_duration_ms"],
        "median_provider_attempt_ms": provider_summary["median_duration_ms"],
        "p95_provider_attempt_ms": provider_summary["p95_duration_ms"],
        "provider_metrics": provider_summary["by_provider"],
        "expected_fact_case_count": len(evaluated_fact_cases),
        "expected_fact_count": total_expected_facts,
        "matched_expected_fact_count": matched_expected_facts,
        "expected_fact_micro_coverage": expected_fact_micro_coverage,
    }

    output_path = input_path.with_name(
        f"{input_path.stem}_scores.json"
    )

    output_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    def format_percentage(value):
        return f"{value:.2%}" if value is not None else "N/A"
    
    def format_ms(value):
        return f"{value:.2f} ms" if value is not None else "N/A"

    print("\n========== POLICYLENS EVALUATION ==========")
    print(f"Cases: {summary['case_count']}")
    print(f"Recall@{args.top_k}: {summary['recall_at_k']:.2%}")
    print(f"Precision@{args.top_k}: {summary['precision_at_k']:.2%}")
    print(f"MRR: {summary['mrr']:.2f}")
    print(
        "Expected answer accuracy (generated answers): "
        + format_percentage(summary["expected_answer_accuracy"])
    )
    print(
        "End-to-end answer success (all answerable cases): "
        + format_percentage(summary["end_to_end_answer_success_rate"])
    )
    print(
        "Generation success rate: "
        + format_percentage(summary["generation_success_rate"])
    )
    print(f"Provider error cases: {summary['provider_error_case_count']}")
    print(f"Provider rate-limit cases: {summary['provider_rate_limit_case_count']}")
    print(f"Provider attempts: {summary['provider_attempt_count']}")
    print(f"Provider failed attempts: {summary['provider_failure_attempt_count']}")
    print(
        "Provider request success rate: "
        + format_percentage(summary["provider_success_rate"])
    )
    print(f"Provider rate-limit attempts: {summary['provider_rate_limit_attempt_count']}")
    print("Average provider attempt time: " + format_ms(summary["average_provider_attempt_ms"]))
    print("Median provider attempt time: " + format_ms(summary["median_provider_attempt_ms"]))
    print("P95 provider attempt time: " + format_ms(summary["p95_provider_attempt_ms"]))
    for provider_name, provider_data in summary["provider_metrics"].items():
        print(
            f"  {provider_name}: {provider_data['success_count']} succeeded, "
            f"{provider_data['failure_count']} failed; "
            f"avg={format_ms(provider_data['average_duration_ms'])}, "
            f"p95={format_ms(provider_data['p95_duration_ms'])}"
        )
    print(
        "Non-truncated generation rate: "
        + format_percentage(summary["generation_completeness_rate"])
    )
    print(
        "Gold evidence citation coverage: "
        + format_percentage(summary["gold_evidence_citation_coverage"])
    )
    print(
        "Average retrieval time: "
        + format_ms(summary["average_retrieval_ms"])
    )
    print(
        "Average generation time: "
        + format_ms(summary["average_generation_ms"])
    )
    print(
        "Average total time: "
        + format_ms(summary["average_total_ms"])
    )
    print(
        "Expected-fact coverage (micro): "
        + format_percentage(summary["expected_fact_micro_coverage"])
    )
    print(
        "Annotated cases evaluated: "
        f"{summary['expected_fact_case_count']}"
    )   
    print(
        "Abstention accuracy: "
        + format_percentage(summary["abstention_accuracy"])
    )
    print(f"Answerable cases: {summary['answerable_case_count']}")
    print(f"Unanswerable cases: {summary['unanswerable_case_count']}")
    print("===========================================")
    print(f"\nDetailed scores saved to: {output_path}")


if __name__ == "__main__":
    main()
