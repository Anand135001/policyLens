"""
Aggregate PolicyLens provider reliability from scored benchmark JSON files.

The report deduplicates repeated score files for the same (run_id, case_id).
This is important when a benchmark is rescored with updated annotations:
the same provider request must not be counted twice.

Examples:
    uv run python evals/analyze_provider_reliability.py

    uv run python evals/analyze_provider_reliability.py \
        --input evals/runs/run_a_scores.json evals/runs/run_b_scores.json

    uv run python evals/analyze_provider_reliability.py \
        --input-dir evals/runs --pattern "*_scores.json" \
        --output evals/runs/provider_reliability.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median
from typing import Any


GENERATION_STATUSES = {"generated", "generation_failed"}


def _as_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number < 0 or number == float("inf") or number != number:
        return None
    return number


def _as_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _nearest_rank_percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, int((percentile * len(ordered)) + 0.999999))
    return ordered[min(rank - 1, len(ordered) - 1)]


def classify_failure(attempt: dict[str, Any]) -> str:
    """Classify failures from explicit metadata, HTTP codes, or legacy text."""
    explicit = str(attempt.get("error_category") or "").strip().casefold()
    if explicit:
        return explicit

    status_code = _as_int(attempt.get("http_status_code"))
    error_code = _as_int(attempt.get("provider_error_code"))

    detail = " ".join(
        str(attempt.get(key) or "")
        for key in (
            "error_type",
            "error",
            "provider_error_type",
            "provider_error_message",
        )
    ).casefold()

    if (
        status_code == 429
        or error_code == 429
        or "resource_exhausted" in detail
        or "rate limit" in detail
        or "rate_limit" in detail
        or "too many requests" in detail
        or re.search(r"\b429\b", detail)
    ):
        return "rate_limit"

    if status_code in {408, 504} or error_code in {408, 504}:
        return "timeout"
    if status_code in {401, 403} or error_code in {401, 403}:
        return "authentication"

    if (
        (status_code is not None and 500 <= status_code <= 599)
        or (error_code is not None and 500 <= error_code <= 599)
        or re.search(r"\b5\d{2}\b", detail)
        or "servererror" in detail
        or "server error" in detail
        or "unavailable" in detail
    ):
        return "server_error"

    if "timeout" in detail or "deadline_exceeded" in detail:
        return "timeout"
    if "connecterror" in detail or "connectionerror" in detail:
        return "connection_error"
    if "empty response" in detail or "empty_response" in detail:
        return "empty_response"
    if "empty_choices" in detail or "no completion choices" in detail:
        return "empty_choices"
    if "invalid json" in detail or "invalid_json" in detail:
        return "invalid_json"
    if "reasoning_budget_exhausted" in detail:
        return "reasoning_budget_exhausted"
    if "output_budget_exhausted" in detail:
        return "output_budget_exhausted"

    return "unknown"


def attempt_status(attempt: dict[str, Any]) -> str:
    status = str(attempt.get("status") or "unknown").strip().casefold()
    if status in {"success", "succeeded", "ok"}:
        return "success"
    if status in {"failed", "failure", "error"}:
        return "failed"
    return "unknown"


def _attempt_quality(attempts: list[dict[str, Any]]) -> tuple[int, int, int]:
    """Prefer a duplicate case record with richer attempt instrumentation."""
    structured = sum(
        1
        for item in attempts
        if any(
            item.get(field) is not None
            for field in (
                "duration_ms",
                "error_category",
                "http_status_code",
                "provider_error_code",
                "response_id",
                "usage",
            )
        )
    )
    durations = sum(item.get("duration_ms") is not None for item in attempts)
    return len(attempts), structured, durations


def _load_json(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as file:
            value = json.load(file)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: invalid JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return value


def _new_provider_group() -> dict[str, Any]:
    return {
        "attempt_count": 0,
        "success_count": 0,
        "failure_count": 0,
        "unknown_status_count": 0,
        "latencies_ms": [],
        "failure_categories": Counter(),
        "http_status_codes": Counter(),
        "run_ids": set(),
    }


def _finalize_provider_group(group: dict[str, Any]) -> dict[str, Any]:
    latencies = group["latencies_ms"]
    attempts = group["attempt_count"]
    return {
        "attempt_count": attempts,
        "success_count": group["success_count"],
        "failure_count": group["failure_count"],
        "unknown_status_count": group["unknown_status_count"],
        "success_rate": (
            group["success_count"] / attempts if attempts else None
        ),
        "latency_sample_count": len(latencies),
        "average_duration_ms": mean(latencies) if latencies else None,
        "median_duration_ms": median(latencies) if latencies else None,
        "p95_duration_ms": _nearest_rank_percentile(latencies, 0.95),
        "min_duration_ms": min(latencies) if latencies else None,
        "max_duration_ms": max(latencies) if latencies else None,
        "failure_category_counts": dict(sorted(group["failure_categories"].items())),
        "http_status_code_counts": dict(sorted(group["http_status_codes"].items())),
        "run_count": len(group["run_ids"]),
    }


def build_report(paths: list[Path]) -> dict[str, Any]:
    """
    Build one report from score files.

    Multiple score files may represent the same underlying benchmark run
    (for example, the same JSONL rescored after adding expected facts).
    Case records are therefore keyed by run_id + case_id. Where duplicate
    records exist, the record with the richest provider-attempt diagnostics
    is retained for provider and case-level aggregation.
    """
    warnings: list[str] = []
    raw_case_record_count = 0
    raw_generation_status_counts: Counter[str] = Counter()
    file_run_ids: dict[str, list[str]] = defaultdict(list)

    # Keyed by actual benchmark run and case, not score-file path.
    unique_cases: dict[tuple[str, str], dict[str, Any]] = {}
    duplicate_case_records = 0

    score_files_with_attempts = 0

    for path in paths:
        data = _load_json(path)
        run_id = str(data.get("run_id") or path.stem.removesuffix("_scores"))
        file_run_ids[run_id].append(path.name)

        cases = data.get("cases")
        if not isinstance(cases, list):
            warnings.append(f"{path.name}: no per-case details; skipped")
            continue

        file_has_attempts = False

        for index, case in enumerate(cases, start=1):
            if not isinstance(case, dict):
                continue

            raw_case_record_count += 1
            status = str(case.get("generation_status") or "unknown")
            raw_generation_status_counts[status] += 1

            case_id = str(case.get("case_id") or f"case-{index}")
            key = (run_id, case_id)

            attempts = case.get("provider_attempts")
            if not isinstance(attempts, list):
                attempts = []
            attempts = [item for item in attempts if isinstance(item, dict)]

            if attempts:
                file_has_attempts = True

            token_usage = case.get("token_usage")
            if not isinstance(token_usage, dict):
                token_usage = {}

            candidate = {
                "run_id": run_id,
                "case_id": case_id,
                "generation_status": status,
                "generation_provider": case.get("generation_provider"),
                "generation_model": case.get("generation_model"),
                "token_usage": token_usage,
                "provider_attempts": attempts,
                "source_file": path.name,
            }

            existing = unique_cases.get(key)
            if existing is None:
                unique_cases[key] = candidate
            else:
                duplicate_case_records += 1
                token_fields = (
                    "prompt_token_count",
                    "candidates_token_count",
                    "thoughts_token_count",
                    "total_token_count",
                )

                def record_quality(record):
                    usage_count = sum(
                        record.get("token_usage", {}).get(field) is not None
                        for field in token_fields
                    )
                    return (
                        *_attempt_quality(record["provider_attempts"]),
                        usage_count,
                    )

                existing_quality = record_quality(existing)
                candidate_quality = record_quality(candidate)

                if candidate_quality > existing_quality:
                    unique_cases[key] = candidate

        if file_has_attempts:
            score_files_with_attempts += 1

    duplicate_run_ids = {
        run_id: sorted(files)
        for run_id, files in file_run_ids.items()
        if len(files) > 1
    }
    if duplicate_run_ids:
        warnings.append(
            f"{len(duplicate_run_ids)} run_id(s) appear in multiple score files. "
            "Repeated run/case records were deduplicated; the record with the "
            "richest provider-attempt diagnostics was retained."
        )

    cases = list(unique_cases.values())
    status_counts: Counter[str] = Counter(
        str(case["generation_status"]) for case in cases
    )

    generation_cases = [
        case for case in cases
        if case["generation_status"] in GENERATION_STATUSES
    ]
    generation_cases_with_attempts = [
        case for case in generation_cases if case["provider_attempts"]
    ]
    generation_cases_without_attempts = [
        case for case in generation_cases if not case["provider_attempts"]
    ]

    generation_failed_cases = [
        case for case in cases
        if case["generation_status"] == "generation_failed"
    ]
    generation_failed_with_attempts = [
        case for case in generation_failed_cases if case["provider_attempts"]
    ]
    generation_failed_without_attempts = [
        case for case in generation_failed_cases if not case["provider_attempts"]
    ]
    generated_without_attempts = [
        case for case in cases
        if (
            case["generation_status"] == "generated"
            and not case["provider_attempts"]
        )
    ]

    generated_cases = [
        case for case in cases
        if case["generation_status"] == "generated"
    ]

    all_attempts = [
        attempt
        for case in cases
        for attempt in case["provider_attempts"]
    ]
    attempts_with_latency = [
        attempt for attempt in all_attempts
        if _as_float(attempt.get("duration_ms")) is not None
    ]
    failed_attempts_for_coverage = [
        attempt for attempt in all_attempts
        if attempt_status(attempt) == "failed"
    ]
    classified_failed_attempts = [
        attempt for attempt in failed_attempts_for_coverage
        if classify_failure(attempt) != "unknown"
    ]

    token_fields = (
        "prompt_token_count",
        "candidates_token_count",
        "thoughts_token_count",
        "total_token_count",
    )

    def valid_token_value(value):
        value = _as_int(value)
        return value if value is not None and value >= 0 else None

    token_usage_by_case = {}
    for case in generated_cases:
        usage = case.get("token_usage") or {}
        token_usage_by_case[(case["run_id"], case["case_id"])] = {
            field: valid_token_value(usage.get(field))
            for field in token_fields
        }

    generated_cases_with_token_usage = [
        case for case in generated_cases
        if any(
            token_usage_by_case[(case["run_id"], case["case_id"])][field] is not None
            for field in token_fields
        )
    ]

    token_field_counts = {
        field: sum(
            token_usage_by_case[(case["run_id"], case["case_id"])][field] is not None
            for case in generated_cases
        )
        for field in token_fields
    }

    token_field_averages = {}
    for field in token_fields:
        values = [
            token_usage_by_case[(case["run_id"], case["case_id"])][field]
            for case in generated_cases
            if token_usage_by_case[(case["run_id"], case["case_id"])][field] is not None
        ]
        token_field_averages[field] = mean(values) if values else None

    provider_groups: dict[str, dict[str, Any]] = defaultdict(_new_provider_group)
    model_groups: dict[str, dict[str, Any]] = defaultdict(_new_provider_group)

    total_attempts = 0
    total_successes = 0
    total_failures = 0
    provider_failure_cases = 0
    fallback_cases = 0
    fallback_successes = 0
    all_latencies: list[float] = []
    error_category_counts: Counter[str] = Counter()

    for case in cases:
        run_id = case["run_id"]
        attempts = case["provider_attempts"]
        normalized_statuses = [attempt_status(item) for item in attempts]

        case_has_failure = any(status == "failed" for status in normalized_statuses)
        if case_has_failure:
            provider_failure_cases += 1

        for attempt, status in zip(attempts, normalized_statuses):
            provider = str(attempt.get("provider") or "unknown").strip() or "unknown"
            model = str(attempt.get("model") or "unknown").strip() or "unknown"
            duration = _as_float(attempt.get("duration_ms"))

            category = classify_failure(attempt) if status == "failed" else None
            if category:
                error_category_counts[category] += 1

            for key, groups in (
                (provider, provider_groups),
                (f"{provider}/{model}", model_groups),
            ):
                stats = groups[key]
                stats["attempt_count"] += 1
                stats["run_ids"].add(run_id)

                if status == "success":
                    stats["success_count"] += 1
                elif status == "failed":
                    stats["failure_count"] += 1
                    stats["failure_categories"][category] += 1
                else:
                    stats["unknown_status_count"] += 1

                if duration is not None:
                    stats["latencies_ms"].append(duration)

                http_code = attempt.get("http_status_code")
                if http_code is not None:
                    stats["http_status_codes"][str(http_code)] += 1

            total_attempts += 1
            if status == "success":
                total_successes += 1
            elif status == "failed":
                total_failures += 1
            if duration is not None:
                all_latencies.append(duration)

        # Count fallback only when a different provider is tried after a
        # failed first provider. Repeated attempts to one provider are retries.
        if len(attempts) > 1:
            first_provider = str(attempts[0].get("provider") or "unknown")
            later_different_provider = [
                (attempt, status)
                for attempt, status in zip(attempts[1:], normalized_statuses[1:])
                if str(attempt.get("provider") or "unknown") != first_provider
            ]

            if (
                normalized_statuses[0] == "failed"
                and later_different_provider
            ):
                fallback_cases += 1
                if any(status == "success" for _, status in later_different_provider):
                    fallback_successes += 1

    finalized_providers = {
        name: _finalize_provider_group(group)
        for name, group in sorted(provider_groups.items())
    }
    finalized_models = {
        name: _finalize_provider_group(group)
        for name, group in sorted(model_groups.items())
    }

    generation_case_count = len(generation_cases)
    provider_diagnostic_coverage = (
        len(generation_cases_with_attempts) / generation_case_count
        if generation_case_count else None
    )

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_score_file_count": len(paths),
        "score_files_with_provider_attempts": score_files_with_attempts,
        "unique_run_count": len(file_run_ids),
        "duplicate_run_ids": duplicate_run_ids,
        "raw_case_record_count": raw_case_record_count,
        "unique_run_case_count": len(cases),
        "duplicate_case_record_count": duplicate_case_records,
        "generation_status_counts_raw": dict(sorted(raw_generation_status_counts.items())),
        "generation_status_counts": dict(sorted(status_counts.items())),
        "generation_case_count": generation_case_count,
        "generation_cases_with_provider_attempts": len(generation_cases_with_attempts),
        "generation_cases_without_provider_attempts": len(generation_cases_without_attempts),
        "provider_diagnostic_coverage": provider_diagnostic_coverage,
        "provider_attempt_coverage": provider_diagnostic_coverage,
        "provider_attempt_coverage_case_count": len(generation_cases_with_attempts),
        "provider_attempt_coverage_denominator": generation_case_count,
        "latency_coverage": (
            len(attempts_with_latency) / len(all_attempts)
            if all_attempts else None
        ),
        "attempts_with_latency": len(attempts_with_latency),
        "attempts_without_latency": len(all_attempts) - len(attempts_with_latency),
        "latency_sample_count": len(attempts_with_latency),
        "error_classification_coverage": (
            len(classified_failed_attempts) / len(failed_attempts_for_coverage)
            if failed_attempts_for_coverage else None
        ),
        "failed_attempts_with_classified_error": len(classified_failed_attempts),
        "failed_attempts_with_unknown_error": (
            len(failed_attempts_for_coverage) - len(classified_failed_attempts)
        ),
        "token_usage_coverage": (
            len(generated_cases_with_token_usage) / len(generated_cases)
            if generated_cases else None
        ),
        "generated_cases_with_token_usage": len(generated_cases_with_token_usage),
        "generated_cases_without_token_usage": (
            len(generated_cases) - len(generated_cases_with_token_usage)
        ),
        "token_field_coverage": {
            field: {
                "recorded_count": count,
                "eligible_generated_case_count": len(generated_cases),
                "coverage": count / len(generated_cases) if generated_cases else None,
                "average": token_field_averages[field],
            }
            for field, count in token_field_counts.items()
        },
        "generation_failed_case_count": len(generation_failed_cases),
        "generation_failed_with_attempts": len(generation_failed_with_attempts),
        "generation_failed_without_attempts": len(generation_failed_without_attempts),
        "generated_without_attempts": len(generated_without_attempts),
        "cases_with_provider_failures": provider_failure_cases,
        "provider_attempt_count": total_attempts,
        "provider_success_count": total_successes,
        "provider_failure_count": total_failures,
        "provider_request_success_rate": (
            total_successes / total_attempts if total_attempts else None
        ),
        "average_provider_attempt_ms": (
            mean(all_latencies) if all_latencies else None
        ),
        "median_provider_attempt_ms": (
            median(all_latencies) if all_latencies else None
        ),
        "p95_provider_attempt_ms": _nearest_rank_percentile(all_latencies, 0.95),
        "fallback_case_count": fallback_cases,
        "fallback_success_count": fallback_successes,
        "fallback_success_rate": (
            fallback_successes / fallback_cases if fallback_cases else None
        ),
        "provider_error_category_counts": dict(sorted(error_category_counts.items())),
        "providers": finalized_providers,
        "models": finalized_models,
        "warnings": warnings,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Aggregate provider reliability across PolicyLens scored runs."
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--input",
        nargs="+",
        type=Path,
        help="One or more *_scores.json files to aggregate.",
    )
    source.add_argument(
        "--input-dir",
        type=Path,
        default=Path("evals/runs"),
        help="Directory containing *_scores.json files (default: evals/runs).",
    )
    parser.add_argument(
        "--pattern",
        default="*_scores.json",
        help='File glob used with --input-dir (default: "*_scores.json").',
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("evals/runs/provider_reliability.json"),
        help="Output report path.",
    )
    args = parser.parse_args()

    if args.input:
        paths = sorted({path.resolve() for path in args.input})
    else:
        if not args.input_dir.is_dir():
            parser.error(f"Input directory does not exist: {args.input_dir}")
        paths = sorted(path.resolve() for path in args.input_dir.glob(args.pattern))

    if not paths:
        parser.error("No scored run files matched the input selection.")

    missing = [path for path in paths if not path.is_file()]
    if missing:
        parser.error("Input file(s) not found: " + ", ".join(str(path) for path in missing))

    try:
        report = build_report(paths)
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    def pct(value: float | None) -> str:
        return f"{value:.2%}" if value is not None else "N/A"

    def ms(value: float | None) -> str:
        return f"{value:.2f} ms" if value is not None else "N/A"

    print("\n========== PROVIDER RELIABILITY REPORT ==========")
    print(f"Score files: {report['source_score_file_count']}")
    print(f"Unique benchmark runs: {report['unique_run_count']}")
    print(f"Raw case records: {report['raw_case_record_count']}")
    print(f"Unique run/case records: {report['unique_run_case_count']}")
    print(f"Duplicate case records removed: {report['duplicate_case_record_count']}")
    print(f"Generation status counts: {report['generation_status_counts']}")
    print(f"Generation cases: {report['generation_case_count']}")
    print(
        "Generation cases with provider attempts: "
        f"{report['generation_cases_with_provider_attempts']}"
    )
    print(
        "Generation cases without provider attempts: "
        f"{report['generation_cases_without_provider_attempts']}"
    )
    print(f"Provider attempt coverage: {pct(report['provider_attempt_coverage'])}")
    print(
        "Latency coverage: "
        f"{report['attempts_with_latency']}/{report['provider_attempt_count']} "
        f"({pct(report['latency_coverage'])})"
    )
    print(
        "Error classification coverage: "
        f"{report['failed_attempts_with_classified_error']}/"
        f"{report['provider_failure_count']} "
        f"({pct(report['error_classification_coverage'])})"
    )
    print(
        "Token usage coverage: "
        f"{report['generated_cases_with_token_usage']}/"
        f"{report['generation_status_counts'].get('generated', 0)} "
        f"({pct(report['token_usage_coverage'])})"
    )
    print("Token field coverage:")
    for field, metrics in report["token_field_coverage"].items():
        print(
            f"  {field}: {metrics['recorded_count']}/"
            f"{metrics['eligible_generated_case_count']} "
            f"({pct(metrics['coverage'])}); avg={metrics['average']}"
        )
    print(f"Generation-failed cases: {report['generation_failed_case_count']}")
    print(f"  With attempts: {report['generation_failed_with_attempts']}")
    print(f"  Without attempts: {report['generation_failed_without_attempts']}")
    print(f"Generated cases without attempts: {report['generated_without_attempts']}")
    print(f"Cases with provider failures: {report['cases_with_provider_failures']}")
    print(f"Provider attempts: {report['provider_attempt_count']}")
    print(f"Successful attempts: {report['provider_success_count']}")
    print(f"Failed attempts: {report['provider_failure_count']}")
    print(f"Provider request success rate: {pct(report['provider_request_success_rate'])}")
    print(f"Average provider latency: {ms(report['average_provider_attempt_ms'])}")
    print(f"Median provider latency: {ms(report['median_provider_attempt_ms'])}")
    print(f"P95 provider latency: {ms(report['p95_provider_attempt_ms'])}")
    print(f"Fallback cases: {report['fallback_case_count']}")
    print(f"Successful fallbacks: {report['fallback_success_count']}")
    print(f"Fallback success rate: {pct(report['fallback_success_rate'])}")

    print("\nPer-provider:")
    for provider, metrics in report["providers"].items():
        print(
            f"  {provider}: {metrics['success_count']} succeeded, "
            f"{metrics['failure_count']} failed, "
            f"success={pct(metrics['success_rate'])}, "
            f"median={ms(metrics['median_duration_ms'])}"
        )

    if report["duplicate_run_ids"]:
        print("\nDuplicate run IDs:")
        for run_id, files in report["duplicate_run_ids"].items():
            print(f"  {run_id}: {', '.join(files)}")

    if report["warnings"]:
        print("\nWarnings:")
        for warning in report["warnings"]:
            print(f"  - {warning}")

    print(f"\nReport saved to: {args.output}")
    print("=================================================")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
