import argparse
import json
import re
import unicodedata
from datetime import date
from pathlib import Path
from statistics import mean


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
        "provider_request_attempts": generation.get("provider_request_attempts"),
        "provider_retry_policy": generation.get("provider_retry_policy"),
        "provider_error": generation.get("provider_error"),
        "provider_error_category": (
            generation.get("provider_error") or {}
        ).get("category"),
        "provider_http_status_code": (
            generation.get("provider_error") or {}
        ).get("http_status_code"),
        "provider_suggested_retry_delay_seconds": (
            generation.get("provider_error") or {}
        ).get("suggested_retry_delay_seconds"),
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

    summary = {
        "run_id": results[0].get("run_id"),
        "system": results[0].get("system", {}).get(
            "retrieval_method", "unknown"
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
            1 for item in scored_cases if item["provider_error"] is not None
        ),
        "provider_rate_limit_case_count": sum(
            1 for item in scored_cases
            if item["provider_error_category"] == "rate_limit"
        ),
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
