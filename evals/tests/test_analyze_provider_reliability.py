import json

import pytest

from evals.analyze_provider_reliability import (
    attempt_status,
    build_report,
    classify_failure,
)


@pytest.mark.parametrize(
    ("attempt", "expected"),
    [
        ({"http_status_code": 429}, "rate_limit"),
        ({"http_status_code": 403}, "authentication"),
        ({"http_status_code": 503}, "server_error"),
        ({"error_type": "TimeoutError"}, "timeout"),
        ({"error_type": "ConnectError"}, "connection_error"),
        ({"error": "empty response"}, "empty_response"),
        ({}, "unknown"),
    ],
)
def test_classifies_provider_failures(attempt, expected):
    assert classify_failure(attempt) == expected


def test_explicit_error_category_takes_priority():
    attempt = {
        "error_category": "custom_provider_error",
        "http_status_code": 429,
    }

    assert classify_failure(attempt) == "custom_provider_error"


@pytest.mark.parametrize(
    ("raw_status", "expected"),
    [
        ("success", "success"),
        ("succeeded", "success"),
        ("ok", "success"),
        ("failed", "failed"),
        ("failure", "failed"),
        ("error", "failed"),
        ("unknown", "unknown"),
    ],
)
def test_normalizes_provider_attempt_status(raw_status, expected):
    assert attempt_status({"status": raw_status}) == expected


def write_score_file(path, cases):
    path.write_text(
        json.dumps({
            "run_id": "run-001",
            "cases": cases,
        }),
        encoding="utf-8",
    )
    return path


def test_build_report_aggregates_provider_reliability(tmp_path):
    first_file = write_score_file(
        tmp_path / "first_scores.json",
        [
            {
                "case_id": "duplicate-case",
                "generation_status": "generated",
                "provider_attempts": [
                    {
                        "provider": "gemini",
                        "model": "gemini-test",
                        "status": "failed",
                    }
                ],
                "token_usage": {},
            },
            {
                "case_id": "fallback-case",
                "generation_status": "generated",
                "provider_attempts": [
                    {
                        "provider": "gemini",
                        "model": "gemini-test",
                        "status": "failed",
                        "http_status_code": 429,
                        "duration_ms": 100,
                    },
                    {
                        "provider": "openrouter",
                        "model": "openrouter-test",
                        "status": "success",
                        "duration_ms": 250,
                    },
                ],
                "token_usage": {
                    "prompt_token_count": 30,
                    "candidates_token_count": 15,
                    "thoughts_token_count": 5,
                    "total_token_count": 50,
                },
            },
            {
                "case_id": "timeout-case",
                "generation_status": "generation_failed",
                "provider_attempts": [
                    {
                        "provider": "gemini",
                        "model": "gemini-test",
                        "status": "failed",
                        "error_type": "TimeoutError",
                        "duration_ms": 400,
                    }
                ],
                "token_usage": {},
            },
            {
                "case_id": "no-attempt-case",
                "generation_status": "generated",
                "provider_attempts": [],
                "token_usage": {},
            },
        ],
    )

    second_file = write_score_file(
        tmp_path / "second_scores.json",
        [
            {
                "case_id": "duplicate-case",
                "generation_status": "generated",
                "provider_attempts": [
                    {
                        "provider": "gemini",
                        "model": "gemini-test",
                        "status": "failed",
                        "http_status_code": 429,
                        "duration_ms": 120,
                    }
                ],
                "token_usage": {
                    "prompt_token_count": 10,
                    "candidates_token_count": 5,
                    "thoughts_token_count": 2,
                    "total_token_count": 17,
                },
            }
        ],
    )

    report = build_report([first_file, second_file])

    # Duplicate records should not inflate benchmark counts.
    assert report["raw_case_record_count"] == 5
    assert report["unique_run_case_count"] == 4
    assert report["duplicate_case_record_count"] == 1

    # Provider instrumentation coverage.
    assert report["generation_case_count"] == 4
    assert report["generation_cases_with_provider_attempts"] == 3
    assert report["provider_diagnostic_coverage"] == 0.75

    # Provider attempts and outcomes.
    assert report["provider_attempt_count"] == 4
    assert report["provider_success_count"] == 1
    assert report["provider_failure_count"] == 3
    assert report["provider_request_success_rate"] == 0.25

    # Failure classification.
    assert report["provider_error_category_counts"] == {
        "rate_limit": 2,
        "timeout": 1,
    }

    # Fallback from Gemini to OpenRouter.
    assert report["fallback_case_count"] == 1
    assert report["fallback_success_count"] == 1
    assert report["fallback_success_rate"] == 1.0

    # Latency statistics.
    assert report["latency_coverage"] == 1.0
    assert report["average_provider_attempt_ms"] == 217.5
    assert report["median_provider_attempt_ms"] == 185.0
    assert report["p95_provider_attempt_ms"] == 400

    # Token usage coverage among generated cases.
    assert report["generated_cases_with_token_usage"] == 2
    assert report["token_usage_coverage"] == pytest.approx(2 / 3)

    # Provider-specific metrics.
    assert report["providers"]["gemini"]["attempt_count"] == 3
    assert report["providers"]["gemini"]["failure_count"] == 3

    assert report["providers"]["openrouter"]["attempt_count"] == 1
    assert report["providers"]["openrouter"]["success_count"] == 1
