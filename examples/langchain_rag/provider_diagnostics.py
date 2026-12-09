"""Provider-error helpers kept independent of optional LangChain packages."""

from __future__ import annotations

import re
from typing import Any


_STATUS_PATTERN = re.compile(
    r"\b(?:HTTP\s*)?(400|401|403|404|408|429|500|502|503|504)\b",
    re.IGNORECASE,
)
_RETRY_DELAY_PATTERN = re.compile(
    r"retry_delay\s*\{\s*seconds:\s*(\d+)"
    r"(?:\s+nanos:\s*(\d+))?",
    re.IGNORECASE,
)
_RETRY_DELAY_DURATION_PATTERN = re.compile(
    r"\bretryDelay\b\s*['\"]?\s*:\s*['\"]?(\d+(?:\.\d+)?)s\b",
    re.IGNORECASE,
)

def describe_provider_error(error: BaseException) -> dict[str, Any]:
    """Extract safe, structured diagnostics from a provider exception.

    The original exception message is kept separately by the caller. This
    function extracts only a status code, retry-delay hint and broad category.
    It does not retry or sleep.
    """
    messages: list[str] = []
    current: BaseException | None = error
    visited: set[int] = set()

    while current is not None and id(current) not in visited:
        visited.add(id(current))
        messages.append(str(current))

        # Some SDK exceptions expose the HTTP status as an integer code.
        code = getattr(current, "code", None)
        if isinstance(code, int):
            status_code = code
        else:
            status_code = None

        if status_code is not None:
            break

        current = current.__cause__ or current.__context__

    combined_message = "\n".join(messages)
    if status_code is None:
        match = _STATUS_PATTERN.search(combined_message)
        status_code = int(match.group(1)) if match else None

    retry_delay_seconds = None

    # Format 1: retry_delay { seconds: 10 nanos: 500000000 }
    delay_match = _RETRY_DELAY_PATTERN.search(combined_message)

    if delay_match:
        seconds = int(delay_match.group(1))
        nanos = int(delay_match.group(2) or 0)
        retry_delay_seconds = seconds + nanos / 1_000_000_000

    else:
        # Format 2: 'retryDelay': '46714s'
        duration_match = _RETRY_DELAY_DURATION_PATTERN.search(
            combined_message
        )

        if duration_match:
            retry_delay_seconds = float(duration_match.group(1))

    if status_code == 429:
        category = "rate_limit"
    elif status_code in {500, 502, 503, 504}:
        category = "provider_server_error"
    elif status_code in {408}:
        category = "request_timeout"
    elif status_code in {401, 403}:
        category = "authentication_or_permission"
    elif status_code in {400, 404}:
        category = "invalid_request_or_model"
    elif isinstance(error, (TimeoutError, ConnectionError)):
        category = "network_error"
    else:
        category = "unknown_provider_error"

    return {
        "error_type": type(error).__name__,
        "http_status_code": status_code,
        "category": category,
        "retryable": category in {
            "rate_limit",
            "provider_server_error",
            "request_timeout",
            "network_error",
        },
        "suggested_retry_delay_seconds": retry_delay_seconds,
    }
