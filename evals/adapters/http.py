"""HTTP adapter for connecting an external RAG application to PolicyLens."""

from __future__ import annotations

from collections.abc import Mapping
from time import perf_counter
from typing import Any
from urllib.parse import urlsplit

import httpx
from pydantic import ValidationError

from evals.schemas.rag import RAGRequest, RAGResponse


class RAGConnectionError(RuntimeError):
    """Raised when an external RAG endpoint cannot satisfy the PolicyLens contract."""


class HttpRAGAdapter:
    """Call an external RAG HTTP endpoint and normalize its response.

    The endpoint must accept a JSON RAGRequest and return a JSON
    RAGResponse. No hidden retries are performed: a benchmark case should
    represent one observable request to the connected application.
    """

    def __init__(
        self,
        endpoint: str,
        *,
        timeout_seconds: float = 30.0,
        headers: Mapping[str, str] | None = None,
        top_k: int = 5,
        retrieval_only: bool = False,
        client: httpx.Client | None = None,
    ) -> None:
        parsed = urlsplit(endpoint)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("RAG endpoint must be an absolute HTTP(S) URL.")
        if parsed.username or parsed.password:
            raise ValueError(
                "Do not place credentials in the RAG endpoint URL; use headers instead."
            )
        if parsed.fragment:
            raise ValueError("RAG endpoint URLs must not contain fragments.")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be greater than zero.")
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        self.endpoint = endpoint
        self.top_k = top_k
        self.retrieval_only = retrieval_only
        self._owns_client = client is None
        self._client = client or httpx.Client(
            timeout=httpx.Timeout(timeout_seconds),
            headers=dict(headers or {}),
        )

        if client is not None and headers:
            self._client.headers.update(dict(headers))

    def query(self, request: RAGRequest) -> RAGResponse:
        payload = request.model_dump(mode="json")
        request_metadata = dict(payload.get("metadata") or {})
        integration_metadata = request_metadata.get("policylens")
        if not isinstance(integration_metadata, dict):
            integration_metadata = {}

        integration_metadata.update(
            {"top_k": self.top_k, "retrieval_only": self.retrieval_only}
        )
        request_metadata["policylens"] = integration_metadata
        payload["metadata"] = request_metadata

        started = perf_counter()
        try:
            response = self._client.post(self.endpoint, json=payload)
        except httpx.TimeoutException as exc:
            raise RAGConnectionError(
                f"RAG endpoint timed out ({exc.__class__.__name__})."
            ) from exc
        except httpx.RequestError as exc:
            raise RAGConnectionError(
                f"Could not reach RAG endpoint ({exc.__class__.__name__})."
            ) from exc

        request_ms = (perf_counter() - started) * 1000

        if not response.is_success:
            body = response.text.strip().replace("\n", " ")[:400]
            detail = f" Response: {body}" if body else ""
            raise RAGConnectionError(
                f"RAG endpoint returned HTTP {response.status_code}.{detail}"
            )

        try:
            body: Any = response.json()
        except ValueError as exc:
            raise RAGConnectionError(
                "RAG endpoint returned invalid JSON."
            ) from exc

        if not isinstance(body, dict):
            raise RAGConnectionError(
                "RAG endpoint returned an invalid response: expected a JSON object."
            )

        try:
            result = RAGResponse.model_validate(body)
        except ValidationError as exc:
            issues = []
            for item in exc.errors()[:4]:
                location = ".".join(str(part) for part in item.get("loc", ()))
                issues.append(
                    f"{location or 'response'}: {item.get('msg', 'invalid value')}"
                )
            raise RAGConnectionError(
                "RAG response does not match the PolicyLens response contract. "
                + "; ".join(issues)
            ) from exc

        metadata = dict(result.metadata)
        metadata.setdefault("adapter", "http")
        metadata.setdefault("http_request_ms", round(request_ms, 2))
        if "generation_status" not in metadata:
            if self.retrieval_only:
                metadata["generation_status"] = "skipped_retrieval_only"
            elif result.answer.strip():
                metadata["generation_status"] = "generated"
            elif not result.retrieved_contexts:
                metadata["generation_status"] = "abstained_no_retrieved_chunks"
            else:
                metadata["generation_status"] = "generation_failed"
                metadata.setdefault(
                    "error",
                    "The RAG response contained contexts but no generated answer.",
                )

        return result.model_copy(update={"metadata": metadata})

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> "HttpRAGAdapter":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
