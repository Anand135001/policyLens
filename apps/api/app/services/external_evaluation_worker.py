"""Durable worker for external RAG evaluation jobs.

Run as a separate process:
    uv run python -m app.services.external_evaluation_worker

Workers coordinate through PostgreSQL row locks and renewable leases. If a
worker process dies, another worker can reclaim its jobs after the lease
expires. Execution is at-least-once: a crash may cause an in-progress benchmark
to be restarted, so external RAG query endpoints should be safe to call more
than once.
"""

from __future__ import annotations

import json
import logging
import signal
import socket
import subprocess
import sys
import threading
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlsplit
from uuid import uuid4

from app.core.config import PROJECT_ROOT, get_settings
from app.db.session import SessionLocal
from app.services.external_evaluation_jobs import (
    claim_next_job,
    complete_job,
    decrypt_bearer_token,
    fail_job,
    renew_lease,
)
from evals.adapters.http import HttpRAGAdapter
from evals.engine.runner import run_benchmark


logger = logging.getLogger("policylens.external_evaluation_worker")

RUNS_DIR = PROJECT_ROOT / "evals" / "runs"
SCORER_PATH = PROJECT_ROOT / "evals" / "score_benchmark.py"

POLL_INTERVAL_SECONDS = 1.0
DEFAULT_LEASE_SECONDS = 60
MAX_HEARTBEAT_INTERVAL_SECONDS = 15


def _lease_seconds() -> int:
    return get_settings().external_evaluation_lease_seconds


def _heartbeat_interval(lease_seconds: int) -> float:
    return max(1.0, min(MAX_HEARTBEAT_INTERVAL_SECONDS, lease_seconds / 3))


def _encryption_key() -> str | None:
    value = get_settings().external_evaluation_encryption_key
    return value.get_secret_value() if value is not None else None


def _run_claimed_job(job: dict[str, Any]) -> dict[str, Any]:
    """Execute a claimed benchmark and return artifact metadata."""
    token = decrypt_bearer_token(
        job.get("bearer_token_ciphertext"),
        _encryption_key(),
    )
    run_id = (
        datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        + "_"
        + uuid4().hex[:6]
    )
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    output_path = RUNS_DIR / f"{job['project_name']}_{run_id}.jsonl"
    parsed = urlsplit(job["endpoint"])
    safe_endpoint = f"{parsed.scheme}://{parsed.netloc}{parsed.path}"
    retrieval_only = job["mode"] == "retrieval-only"

    with HttpRAGAdapter(
        endpoint=job["endpoint"],
        timeout_seconds=job["timeout_seconds"],
        headers={"Authorization": f"Bearer {token}"} if token else {},
        top_k=job["top_k"],
        retrieval_only=retrieval_only,
    ) as adapter:
        run_benchmark(
            adapter=adapter,
            cases=job["cases"],
            evidence=job["evidence"],
            output_path=output_path,
            run_id=run_id,
            system_metadata={
                "system_name": job["project_name"],
                "retrieval_method": "external_http",
                "connection_type": "http",
                "connection_endpoint": safe_endpoint,
                "retrieval_only": retrieval_only,
                "top_k": job["top_k"],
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
            str(job["top_k"]),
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
    if not score_path.is_file():
        raise RuntimeError("The benchmark scorer did not create a score report.")
    try:
        with score_path.open("r", encoding="utf-8") as score_file:
            score_data = json.load(score_file)
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError("The benchmark scorer created an unreadable score report.") from exc

    if score_data.get("run_id") != run_id:
        raise RuntimeError("The score report run ID did not match the queued job attempt.")

    return {
        "run_id": score_data["run_id"],
        "case_count": score_data.get("case_count", len(job["cases"])),
        "raw_file": output_path.name,
        "score_file": score_path.name,
    }


def _heartbeat_loop(
    stop_event: threading.Event,
    *,
    job_id: str,
    worker_id: str,
    session_factory,
    lease_seconds: int,
) -> None:
    heartbeat_interval = _heartbeat_interval(lease_seconds)
    while not stop_event.wait(heartbeat_interval):
        try:
            renewed = renew_lease(
                session_factory,
                job_id=job_id,
                worker_id=worker_id,
                lease_seconds=lease_seconds,
            )
            if not renewed:
                logger.warning("Lease for job %s is no longer owned by this worker.", job_id)
                return
        except Exception:
            logger.exception("Could not renew lease for job %s.", job_id)


def process_claimed_job(
    job: dict[str, Any],
    *,
    session_factory=SessionLocal,
) -> None:
    job_id = job["job_id"]
    worker_id = job["worker_id"]
    heartbeat_stop = threading.Event()
    lease_seconds = int(job.get("lease_seconds", _lease_seconds()))
    heartbeat = threading.Thread(
        target=_heartbeat_loop,
        kwargs={
            "stop_event": heartbeat_stop,
            "job_id": job_id,
            "worker_id": worker_id,
            "session_factory": session_factory,
            "lease_seconds": lease_seconds,
        },
        name=f"job-heartbeat-{job_id[:8]}",
        daemon=True,
    )
    heartbeat.start()

    try:
        result = _run_claimed_job(job)
        persisted = complete_job(
            session_factory,
            job_id=job_id,
            worker_id=worker_id,
            run_id=result["run_id"],
            raw_file=result["raw_file"],
            score_file=result["score_file"],
            case_count=result["case_count"],
        )
        if not persisted:
            logger.warning(
                "Job %s completed but its lease was reclaimed; result was not "
                "allowed to overwrite the newer attempt.",
                job_id,
            )
        else:
            logger.info(
                "Job %s succeeded. Run %s contains %s cases.",
                job_id,
                result["run_id"],
                result["case_count"],
            )
    except Exception as exc:
        message = str(exc)
        token = None
        try:
            token = decrypt_bearer_token(
                job.get("bearer_token_ciphertext"),
                _encryption_key(),
            )
        except ValueError:
            pass
        if token:
            message = message.replace(token, "[redacted]")
        failed = fail_job(
            session_factory,
            job_id=job_id,
            worker_id=worker_id,
            error=message,
        )
        if failed:
            logger.exception("Job %s failed: %s", job_id, message)
        else:
            logger.warning("Job %s failed after its lease was reclaimed.", job_id)
    finally:
        heartbeat_stop.set()
        heartbeat.join(timeout=_heartbeat_interval(lease_seconds) + 1)


def run_worker_once(
    *,
    worker_id: str,
    session_factory=SessionLocal,
) -> bool:
    with session_factory() as session:
        lease_seconds = _lease_seconds()
        job = claim_next_job(
            session,
            worker_id=worker_id,
            lease_seconds=lease_seconds,
        )
        if job is not None:
            job["lease_seconds"] = lease_seconds
    if job is None:
        return False
    logger.info(
        "Claimed job %s (attempt %s, %s cases).",
        job["job_id"],
        job["attempt_count"],
        job["case_count"],
    )
    process_claimed_job(job, session_factory=session_factory)
    return True


def run_worker(
    stop_event: threading.Event,
    *,
    worker_id: str,
    session_factory=SessionLocal,
) -> None:
    logger.info("External evaluation worker %s started.", worker_id)
    while not stop_event.is_set():
        try:
            did_work = run_worker_once(
                worker_id=worker_id,
                session_factory=session_factory,
            )
        except Exception:
            logger.exception("Worker loop failed while claiming or running a job.")
            did_work = False
        if not did_work:
            stop_event.wait(POLL_INTERVAL_SECONDS)
    logger.info("External evaluation worker %s stopped.", worker_id)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    stop_event = threading.Event()
    worker_id = f"{socket.gethostname()}-{uuid4().hex[:12]}"
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, lambda *_: stop_event.set())

    run_worker(stop_event, worker_id=worker_id)


if __name__ == "__main__":
    main()
