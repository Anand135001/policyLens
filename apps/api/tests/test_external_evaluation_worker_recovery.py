"""Real-process recovery test for the PostgreSQL external evaluation queue.

This test is enabled only in CI, where a disposable PostgreSQL database
is provisioned and migrated before pytest runs.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from uuid import uuid4

import pytest
from app.core.config import PROJECT_ROOT
from app.db.session import SessionLocal
from app.models.external_evaluation_job import ExternalEvaluationJob
from app.services.external_evaluation_jobs import create_job

LEASE_SECONDS = 10

pytestmark = pytest.mark.skipif(
    os.getenv("POLICYLENS_RUN_WORKER_CRASH_INTEGRATION") != "1",
    reason="Requires the disposable PostgreSQL database provisioned by CI.",
)


def start_fake_rag_server():
    """Start a local HTTP RAG endpoint that blocks only its first request."""

    first_request_started = threading.Event()
    release_first_request = threading.Event()
    first_request_finished = threading.Event()

    state = {"request_count": 0}
    state_lock = threading.Lock()

    response_payload = {
        "answer": "Employees receive 20 days of paid annual leave. [S1]",
        "retrieved_contexts": [
            {
                "context_id": "chunk-1",
                "text": "Employees receive 20 days of paid annual leave.",
                "document_key": "handbook",
                "version_key": "v1",
                "revision_date": "2025-01-01",
                "page_numbers": [1],
                "section": "Leave",
                "rank": 1,
                "score": 0.95,
            }
        ],
        "citations": [
            {"citation_id": "S1", "context_id": "chunk-1"}
        ],
        "metadata": {
            "generation_status": "generated",
            "provider": "integration-test",
            "timing_ms": {
                "retrieval": 1.0,
                "generation": 1.0,
            },
        },
    }

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path != "/query":
                self.send_error(404)
                return

            content_length = int(self.headers.get("Content-Length", "0"))
            self.rfile.read(content_length)

            with state_lock:
                state["request_count"] += 1
                request_number = state["request_count"]

            # Keep the first worker inside its HTTP request until pytest
            # forcefully terminates that worker.
            if request_number == 1:
                first_request_started.set()
                release_first_request.wait(timeout=60)

            body = json.dumps(response_payload).encode("utf-8")

            try:
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                # Expected: the first worker has already been killed.
                pass
            finally:
                if request_number == 1:
                    first_request_finished.set()

        def log_message(self, format, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True

    thread = threading.Thread(
        target=server.serve_forever,
        daemon=True,
    )
    thread.start()

    return (
        server,
        thread,
        first_request_started,
        release_first_request,
        first_request_finished,
        state,
    )


def worker_environment():
    """Build an environment that lets child workers import the project."""

    env = os.environ.copy()

    python_paths = [
        str(PROJECT_ROOT),
        str(PROJECT_ROOT / "apps" / "api"),
    ]

    existing = env.get("PYTHONPATH")
    if existing:
        python_paths.append(existing)

    env["PYTHONPATH"] = os.pathsep.join(python_paths)
    env["POLICYLENS_EXTERNAL_EVALUATION_LEASE_SECONDS"] = str(
        LEASE_SECONDS
    )

    return env


def start_worker(worker_id, env):
    """Run exactly one real worker job in a separate process."""

    code = (
        "from app.services.external_evaluation_worker import run_worker_once; "
        f"run_worker_once(worker_id={worker_id!r})"
    )

    process_options = (
        {"start_new_session": True}
        if os.name == "posix"
        else {}
    )

    return subprocess.Popen(
        [sys.executable, "-c", code],
        cwd=PROJECT_ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        **process_options,
    )


def kill_worker_tree(process):
    """Terminate a worker and any child processes it created."""

    if process.poll() is not None:
        return 
    if os.name == "posix":
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    elif os.name == "nt":
        subprocess.run(
            [
                "taskkill",
                "/PID",
                str(process.pid),
                "/T",
                "/F",
            ],
            capture_output=True,
            check=False,
        )

    elif process.poll() is None:
        process.kill()


def read_job_snapshot(job_id):
    """Read a detached snapshot of the PostgreSQL job record."""

    with SessionLocal() as session:
        job = session.get(ExternalEvaluationJob, job_id)

        if job is None:
            return None

        return {
            "status": job.status,
            "attempt_count": job.attempt_count,
            "worker_id": job.worker_id,
            "lease_expires_at": job.lease_expires_at,
            "run_id": job.run_id,
            "raw_file": job.raw_file,
            "score_file": job.score_file,
        }


def test_real_worker_process_crash_is_recovered_by_postgres_lease():
    project_name = f"crash-recovery-{uuid4().hex}"
    job_id = None

    worker_a = None
    worker_b = None

    (
        server,
        server_thread,
        first_request_started,
        release_first_request,
        first_request_finished,
        server_state,
    ) = start_fake_rag_server()

    endpoint = (
        f"http://127.0.0.1:{server.server_address[1]}/query"
    )

    try:
        # Create a real persistent PostgreSQL job.
        with SessionLocal() as session:
            job = create_job(
                session,
                endpoint=endpoint,
                project_name=project_name,
                bearer_token_ciphertext=None,
                timeout_seconds=30,
                top_k=5,
                mode="full",
                cases=[
                    {
                        "case_id": "case-1",
                        "question": "How many days?",
                        "as_of_date": "2025-01-01",
                        "answerable": True,
                        "expected_answer": "20 days",
                        "expected_version_keys": ["v1"],
                        "gold_evidence_ids": ["ev1"],
                        "stale_evidence_ids": [],
                    }
                ],
                evidence=[
                    {
                        "evidence_id": "ev1",
                        "version_key": "v1",
                        "quote": "Employees receive 20 days of paid annual leave.",
                        "section": "Leave",
                        "page_number": 1,
                    }
                ],
            )
            job_id = job.job_id

        env = worker_environment()

        # Worker A claims the job and blocks inside its first HTTP request.
        worker_a = start_worker("worker-a", env)

        if not first_request_started.wait(timeout=20):
            if worker_a.poll() is None:
                kill_worker_tree(worker_a)

            output, _ = worker_a.communicate(timeout=10)

            pytest.fail("Worker A did not reach the HTTP request.\n" + output)

        assert worker_a.poll() is None, ("Worker A exited before the simulated crash.")

        first_claim = read_job_snapshot(job_id)

        assert first_claim["status"] == "running"
        assert first_claim["attempt_count"] == 1
        assert first_claim["worker_id"] == "worker-a"

        # Simulate an actual process crash, not a graceful shutdown.
        kill_worker_tree(worker_a)
        worker_a_output, _ = worker_a.communicate(timeout=10)

        assert worker_a.returncode != 0, worker_a_output

        # Allow the abandoned HTTP handler to finish.
        release_first_request.set()
        assert first_request_finished.wait(timeout=10)

        # Wait until PostgreSQL says the lease has expired.
        deadline = time.monotonic() + 20

        while time.monotonic() < deadline:
            snapshot = read_job_snapshot(job_id)
            lease = snapshot["lease_expires_at"]

            if lease is not None:
                if lease.tzinfo is None:
                    lease = lease.replace(tzinfo=UTC)

                if lease <= datetime.now(UTC):
                    break

            time.sleep(0.1)
        else:
            pytest.fail("Worker A's lease did not expire.")

        # Worker B must reclaim the same job and complete it.
        worker_b = start_worker("worker-b", env)

        try:
            worker_b_output, _ = worker_b.communicate(timeout=60)
        except subprocess.TimeoutExpired:
            kill_worker_tree(worker_b)
            worker_b_output, _ = worker_b.communicate(timeout=10)
            pytest.fail(
                "Worker B did not finish within 60 seconds.\n"
                + worker_b_output
            )

        assert worker_b.returncode == 0, worker_b_output

        final_job = read_job_snapshot(job_id)

        assert final_job["status"] == "succeeded"
        assert final_job["attempt_count"] == 2
        assert final_job["worker_id"] is None
        assert final_job["lease_expires_at"] is None
        assert final_job["run_id"] is not None
        assert final_job["score_file"] is not None
        assert final_job["raw_file"] is not None

        # One abandoned request plus one successful retry.
        assert server_state["request_count"] == 2

        score_path = (
            PROJECT_ROOT
            / "evals"
            / "runs"
            / final_job["score_file"]
        )

        assert score_path.is_file()

        score = json.loads(score_path.read_text(encoding="utf-8"))
        assert score["run_id"] == final_job["run_id"]
        assert score["case_count"] == 1

    finally:
        # Never leave test workers or HTTP handlers running after a failure.
        release_first_request.set()

        for process in (worker_a, worker_b):
            if process is None:
                continue

            kill_worker_tree(process)

            try:
                process.communicate(timeout=10)
            except subprocess.TimeoutExpired:
                kill_worker_tree(process)
                process.communicate()

        server.shutdown()
        server.server_close()
        server_thread.join(timeout=5)

        # Remove the temporary database record.
        if job_id is not None:
            with SessionLocal() as session:
                stored = session.get(ExternalEvaluationJob, job_id)
                if stored is not None:
                    session.delete(stored)
                    session.commit()

        # Remove raw and scored artifacts from both worker attempts.
        runs_dir = PROJECT_ROOT / "evals" / "runs"
        for artifact in runs_dir.glob(f"{project_name}_*"):
            artifact.unlink(missing_ok=True)
