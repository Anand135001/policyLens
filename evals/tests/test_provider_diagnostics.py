from examples.langchain_rag.provider_diagnostics import describe_provider_error


def test_classifies_rate_limit_and_extracts_retry_delay():
    error = RuntimeError(
        "Error calling model (429): RESOURCE_EXHAUSTED "
        "[retry_delay { seconds: 45 nanos: 500000000 }]"
    )

    result = describe_provider_error(error)

    assert result == {
        "error_type": "RuntimeError",
        "http_status_code": 429,
        "category": "rate_limit",
        "retryable": True,
        "suggested_retry_delay_seconds": 45.5,
    }


def test_classifies_provider_server_error():
    result = describe_provider_error(RuntimeError("503 SERVICE_UNAVAILABLE"))

    assert result["http_status_code"] == 503
    assert result["category"] == "provider_server_error"
    assert result["retryable"] is True


def test_unknown_error_does_not_invent_a_status_code():
    result = describe_provider_error(ValueError("unexpected provider response"))

    assert result["http_status_code"] is None
    assert result["category"] == "unknown_provider_error"
    assert result["suggested_retry_delay_seconds"] is None


def test_parses_google_retry_info_duration():
    error = RuntimeError(
        "429 RESOURCE_EXHAUSTED: "
        "'RetryInfo': {'retryDelay': '46714s'}"
    )

    result = describe_provider_error(error)

    assert result["http_status_code"] == 429
    assert result["category"] == "rate_limit"
    assert result["retryable"] is True
    assert result["suggested_retry_delay_seconds"] == 46714.0
