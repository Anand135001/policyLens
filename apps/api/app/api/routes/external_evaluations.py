"""Local-development API for connecting and evaluating external RAG systems.

This runner is intentionally disabled outside the development environment. A
hosted deployment needs authenticated workspaces and an isolated outbound
runner before it can safely execute user-supplied endpoints.
"""

from __future__ import annotations

import ipaddress
import json
import re
import socket
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit
from uuid import uuid4

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status

from app.core.config import PROJECT_ROOT, get_settings
from evals.adapters.http import HttpRAGAdapter, RAGConnectionError
from evals.cli import CLIError, validate_benchmark
from evals.engine.runner import run_benchmark
from evals.schemas.rag import RAGRequest


router = APIRouter(prefix="/evaluations/external", tags=["External evaluations"])

RUNS_DIR = PROJECT_ROOT / "evals" / "runs"
SCORER_PATH = PROJECT_ROOT / "evals" / "score_benchmark.py"

MAX_BENCHMARK_FILE_BYTES = 5 * 1024 * 1024
MAX_BENCHMARK_CASES = 500
MAX_TIMEOUT_SECONDS = 120.0
MAX_TOP_K = 50

_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="policylens-eval")
_JOBS: dict[str, dict[str, Any]] = {}
_JOBS_LOCK = threading.Lock()


def _settings():
    return get_settings()


def _feature_enabled() -> bool:
    settings = _settings()
    return (
        settings.environment == "development"
        and settings.external_evaluations_enabled
    )


def _require_feature() -> None:
    if not _feature_enabled():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "UI-based external evaluations are disabled. Enable "
                "POLICYLENS_EXTERNAL_EVALUATIONS_ENABLED in a local development "
                "environment. This runner must not be exposed as a hosted service."
            ),
        )


def _validate_endpoint(endpoint: str, *, bearer_token: str | None = None) -> str:
    endpoint = endpoint.strip()
    try:
        parsed = urlsplit(endpoint)
        host = parsed.hostname
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail="Enter a valid HTTP(S) endpoint URL.",
        ) from exc

    if parsed.scheme not in {"http", "https"} or not host:
        raise HTTPException(
            status_code=422,
            detail="Enter an absolute HTTP(S) endpoint URL.",
        )
    if parsed.username or parsed.password:
        raise HTTPException(
            status_code=422,
            detail="Do not put credentials in the endpoint URL. Use the bearer token field.",
        )
    if parsed.fragment:
        raise HTTPException(
            status_code=422,
            detail="Endpoint URLs must not contain fragments.",
        )

    try:
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail="The endpoint URL contains an invalid port.",
        ) from exc

    settings = _settings()

    if not settings.allow_private_rag_endpoints:
        try:
            addresses = {
                item[4][0]
                for item in socket.getaddrinfo(
                    host,
                    port,
                    type=socket.SOCK_STREAM,
                )
            }
        except OSError as exc:
            raise HTTPException(
                status_code=422,
                detail="The endpoint hostname could not be resolved.",
            ) from exc

        if not addresses:
            raise HTTPException(
                status_code=422,
                detail="The endpoint hostname did not resolve to an IP address.",
            )

        for value in addresses:
            try:
                address = ipaddress.ip_address(value)
            except ValueError as exc:
                raise HTTPException(
                    status_code=422,
                    detail="The endpoint resolved to an invalid IP address.",
                ) from exc
            if not address.is_global:
                raise HTTPException(
                    status_code=422,
                    detail=(
                        "Private, loopback, and link-local RAG endpoints are blocked. "
                        "For local development only, set "
                        "POLICYLENS_ALLOW_PRIVATE_RAG_ENDPOINTS=true."
                    ),
                )

    if bearer_token and parsed.scheme != "https":
        try:
            is_loopback = ipaddress.ip_address(host).is_loopback
        except ValueError:
            is_loopback = host.casefold() == "localhost"
        if not is_loopback:
            raise HTTPException(
                status_code=422,
                detail="Use HTTPS when sending a bearer token to a non-local endpoint.",
            )

    return endpoint


def _headers(bearer_token: str | None) -> dict[str, str]:
    token = (bearer_token or "").strip()
    return {"Authorization": f"Bearer {token}"} if token else {}


async def _read_benchmark_file(upload: UploadFile, field_name: str) -> bytes:
    content = await upload.read(MAX_BENCHMARK_FILE_BYTES + 1)
    if not content:
        raise HTTPException(
            status_code=422,
            detail=f"The {field_name} benchmark file is empty.",
        )
    if len(content) > MAX_BENCHMARK_FILE_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"The {field_name} file exceeds the 5 MB limit.",
        )
    try:
        content.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise HTTPException(
            status_code=422,
            detail=f"The {field_name} file must use UTF-8 encoding.",
        ) from exc
    return content


def _validate_uploaded_benchmark(files: dict[str, bytes]) -> tuple[list[dict], list[dict]]:
    with tempfile.TemporaryDirectory(prefix="policylens-benchmark-") as directory:
        benchmark_dir = Path(directory)
        for name, content in files.items():
            (benchmark_dir / name).write_bytes(content)

        try:
            cases, evidence = validate_benchmark(benchmark_dir)
        except (CLIError, OSError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    if len(cases) > MAX_BENCHMARK_CASES:
        raise HTTPException(
            status_code=413,
            detail=f"A UI evaluation is limited to {MAX_BENCHMARK_CASES} cases.",
        )
    return cases, evidence


def _safe_project_name(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "-", value.strip()).strip("-_").lower()
    if not cleaned:
        raise HTTPException(
            status_code=422,
            detail="Project name must contain at least one letter or number.",
        )
    return cleaned[:48]


def _update_job(job_id: str, **values: Any) -> None:
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if job is not None:
            job.update(values)
            job["updated_at"] = datetime.now(timezone.utc).isoformat()


def _execute_job(
    *,
    job_id: str,
    project_name: str,
    endpoint: str,
    bearer_token: str | None,
    timeout_seconds: float,
    top_k: int,
    mode: str,
    cases: list[dict],
    evidence: list[dict],
) -> None:
    _update_job(
        job_id,
        status="running",
        started_at=datetime.now(timezone.utc).isoformat(),
    )

    run_id = (
        datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        + "_"
        + uuid4().hex[:6]
    )
    output_path = RUNS_DIR / f"{project_name}_{run_id}.jsonl"
    parsed = urlsplit(endpoint)
    safe_endpoint = f"{parsed.scheme}://{parsed.netloc}{parsed.path}"
    retrieval_only = mode == "retrieval-only"

    try:
        RUNS_DIR.mkdir(parents=True, exist_ok=True)
        with HttpRAGAdapter(
            endpoint=endpoint,
            timeout_seconds=timeout_seconds,
            headers=_headers(bearer_token),
            top_k=top_k,
            retrieval_only=retrieval_only,
        ) as adapter:
            run_benchmark(
                adapter=adapter,
                cases=cases,
                evidence=evidence,
                output_path=output_path,
                run_id=run_id,
                system_metadata={
                    "system_name": project_name,
                    "retrieval_method": "external_http",
                    "connection_type": "http",
                    "connection_endpoint": safe_endpoint,
                    "retrieval_only": retrieval_only,
                    "top_k": top_k,
                    "benchmark_source": "ui_upload",
                },
            )

        completed = subprocess.run(
            [
                sys.executable,
                str(SCORER_PATH),
                "--input",
                str(output_path),
                "--top-k",
                str(top_k),
            ],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode != 0:
            details = (completed.stderr or completed.stdout or "").strip()
            raise RuntimeError(
                "The benchmark ran, but scoring failed."
                + (f" {details[-1200:]}" if details else "")
            )

        score_path = output_path.with_name(f"{output_path.stem}_scores.json")
        with score_path.open("r", encoding="utf-8") as score_file:
            score_data = json.load(score_file)

        _update_job(
            job_id,
            status="succeeded",
            run_id=score_data["run_id"],
            completed_at=datetime.now(timezone.utc).isoformat(),
            case_count=score_data.get("case_count"),
            score_file=score_path.name,
        )
    except Exception as exc:
        message = str(exc)
        if bearer_token:
            message = message.replace(bearer_token, "[redacted]")
        _update_job(
            job_id,
            status="failed",
            error=message[:1600],
            run_id=run_id if output_path.exists() else None,
            completed_at=datetime.now(timezone.utc).isoformat(),
        )


@router.get("/status", summary="Check external evaluation availability")
def external_evaluation_status():
    settings = _settings()
    enabled = (
        settings.environment == "development"
        and settings.external_evaluations_enabled
    )
    return {
        "enabled": enabled,
        "environment": settings.environment,
        "local_development_only": True,
        "message": (
            "External evaluation runner is ready."
            if enabled
            else "Enable the external evaluation runner in a local development environment."
        ),
    }


@router.post("/test", summary="Test an external RAG endpoint")
def test_external_rag_connection(
    endpoint: str = Form(...),
    test_question: str = Form(...),
    timeout_seconds: float = Form(30.0),
    top_k: int = Form(5),
    bearer_token: str | None = Form(default=None),
):
    _require_feature()
    safe_endpoint = _validate_endpoint(endpoint, bearer_token=bearer_token)

    if not test_question.strip():
        raise HTTPException(status_code=422, detail="Enter a test question.")
    if not 0.5 <= timeout_seconds <= MAX_TIMEOUT_SECONDS:
        raise HTTPException(
            status_code=422,
            detail=f"Timeout must be between 0.5 and {MAX_TIMEOUT_SECONDS:g} seconds.",
        )
    if not 1 <= top_k <= MAX_TOP_K:
        raise HTTPException(
            status_code=422,
            detail=f"Top K must be between 1 and {MAX_TOP_K}.",
        )

    try:
        with HttpRAGAdapter(
            endpoint=safe_endpoint,
            timeout_seconds=timeout_seconds,
            headers=_headers(bearer_token),
            top_k=top_k,
            retrieval_only=True,
        ) as adapter:
            response = adapter.query(
                RAGRequest(
                    case_id="__policylens_ui_connection_test__",
                    question=test_question.strip(),
                    as_of_date=date.today(),
                    metadata={"policylens": {"probe": True}},
                )
            )
    except (ValueError, RAGConnectionError) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return {
        "status": "connected",
        "endpoint_host": urlsplit(safe_endpoint).hostname,
        "retrieved_context_count": len(response.retrieved_contexts),
        "message": "The endpoint returned a valid PolicyLens response.",
    }


@router.post(
    "/runs",
    status_code=status.HTTP_202_ACCEPTED,
    summary="Start an external RAG evaluation",
)
async def start_external_evaluation(
    endpoint: str = Form(...),
    project_name: str = Form(...),
    timeout_seconds: float = Form(30.0),
    top_k: int = Form(5),
    mode: str = Form("full"),
    bearer_token: str | None = Form(default=None),
    documents_file: UploadFile = File(...),
    versions_file: UploadFile = File(...),
    evidence_file: UploadFile = File(...),
    cases_file: UploadFile = File(...),
):
    _require_feature()
    safe_endpoint = _validate_endpoint(endpoint, bearer_token=bearer_token)
    safe_project_name = _safe_project_name(project_name)

    if not 0.5 <= timeout_seconds <= MAX_TIMEOUT_SECONDS:
        raise HTTPException(
            status_code=422,
            detail=f"Timeout must be between 0.5 and {MAX_TIMEOUT_SECONDS:g} seconds.",
        )
    if not 1 <= top_k <= MAX_TOP_K:
        raise HTTPException(
            status_code=422,
            detail=f"Top K must be between 1 and {MAX_TOP_K}.",
        )
    if mode not in {"full", "retrieval-only"}:
        raise HTTPException(
            status_code=422,
            detail="Mode must be either 'full' or 'retrieval-only'.",
        )

    files = {
        "documents.jsonl": await _read_benchmark_file(documents_file, "documents"),
        "versions.jsonl": await _read_benchmark_file(versions_file, "versions"),
        "evidence.jsonl": await _read_benchmark_file(evidence_file, "evidence"),
        "cases.jsonl": await _read_benchmark_file(cases_file, "cases"),
    }
    cases, evidence = _validate_uploaded_benchmark(files)

    with _JOBS_LOCK:
        active_jobs = sum(
            1 for job in _JOBS.values()
            if job["status"] in {"queued", "running"}
        )
        if active_jobs >= 1:
            raise HTTPException(
                status_code=409,
                detail="An evaluation is already running. Wait for it to finish before starting another.",
            )

        job_id = uuid4().hex
        now = datetime.now(timezone.utc).isoformat()
        _JOBS[job_id] = {
            "job_id": job_id,
            "status": "queued",
            "project_name": project_name.strip()[:80],
            "run_id": None,
            "case_count": len(cases),
            "error": None,
            "created_at": now,
            "updated_at": now,
            "started_at": None,
            "completed_at": None,
        }

    _EXECUTOR.submit(
        _execute_job,
        job_id=job_id,
        project_name=safe_project_name,
        endpoint=safe_endpoint,
        bearer_token=bearer_token,
        timeout_seconds=timeout_seconds,
        top_k=top_k,
        mode=mode,
        cases=cases,
        evidence=evidence,
    )

    return {
        "job_id": job_id,
        "status": "queued",
        "case_count": len(cases),
    }


@router.get("/jobs/{job_id}", summary="Get external evaluation job status")
def get_external_evaluation_job(job_id: str):
    _require_feature()
    if not re.fullmatch(r"[a-f0-9]{32}", job_id):
        raise HTTPException(status_code=404, detail="Evaluation job not found.")

    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Evaluation job not found.")
        return dict(job)
