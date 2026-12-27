# External RAG evaluation from the UI

The Evaluations page can connect to an existing HTTP RAG application and run
the PolicyLens benchmark engine against it. Your RAG application remains
outside PolicyLens; the API endpoint is called for each benchmark case.

## Enable the local workflow

This UI runner is for local development only. It is not safe to expose as a
public hosted service: workspaces are not authenticated, there is no tenant
isolation, and the worker process is not sandboxed from the host network or
internal services. Job state is persisted in PostgreSQL, but this does not
make an unauthenticated shared endpoint runner safe for hosted use.

Copy the local environment template and keep these settings enabled only while
running PolicyLens locally:

```dotenv
POLICYLENS_ENVIRONMENT=development
POLICYLENS_EXTERNAL_EVALUATIONS_ENABLED=true
POLICYLENS_ALLOW_PRIVATE_RAG_ENDPOINTS=true
# Required only when a connection uses a bearer token:
POLICYLENS_EXTERNAL_EVALUATION_ENCRYPTION_KEY=<generated-fernet-key>
```

Restart the FastAPI process after changing environment variables. Do not set
the environment to `staging` or `production` to make this workflow available;
the API intentionally disables UI-based external execution outside
`development`.

The checked-in `.env.example` keeps external execution and private endpoint
access disabled. The values above are an explicit local opt-in, not deployment
settings.

The private-endpoint flag is for local targets such as
`http://127.0.0.1:8000/query`. Keep the API bound to `127.0.0.1` (the default
Uvicorn bind address) and do not start it with `--host 0.0.0.0` while private
endpoint access is enabled. Never expose this API to the public internet with
these settings.

## Connect an application

Open **Evaluations** and enter the HTTP endpoint that accepts the PolicyLens
request contract. The optional bearer token is sent as an
`Authorization: Bearer ...` header. When a run is queued, the token is
encrypted with Fernet before it is stored in PostgreSQL. The worker decrypts
it only when executing that job. Jobs without a bearer token do not need an
encryption key.

Generate a local key with:

```powershell
uv run python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
```

Put the generated value in your private `.env`. Keep the same key available
to the API and every worker process. Do not commit it. Losing or changing the
key makes already queued token-bearing jobs impossible to decrypt; key
rotation requires re-encrypting pending credentials with a deliberate
migration procedure.

Select **Test connection**. PolicyLens sends one retrieval-only request using
the test question and checks that the response is a valid JSON
`RAGResponse`. A successful connection test confirms reachability and
response shape; it does not establish that the benchmark labels are correct.

The endpoint must accept a JSON object with `case_id`, `question`,
`as_of_date`, and `metadata`, and return the standardized response documented
in [the external RAG CLI guide](external-rag-cli.md).

## Upload benchmark annotations

Upload the four JSONL files used by the benchmark:

- `documents.jsonl`: document identities and metadata.
- `versions.jsonl`: version keys and revision dates.
- `evidence.jsonl`: evidence IDs, version keys, quoted text, sections and pages.
- `cases.jsonl`: questions, as-of dates, expected versions, gold/stale evidence
  IDs, and expected answers/facts.

These files contain the evaluation ground truth. PolicyLens validates their
structure and references before starting a run; it does not infer the gold
evidence or expected version keys from your RAG application.

Each uploaded file is limited to 5 MB, and a UI run is limited to 500 cases.
The runner supports a timeout between 0.5 and 120 seconds and a top-K value
between 1 and 50.

## Run and inspect

Apply the database migration before using the queue:

```powershell
Push-Location apps/api
uv run alembic upgrade head
Pop-Location
```

Run the API in one terminal. From the repository root in PowerShell:

```powershell
$env:PYTHONPATH = "$(Get-Location);$(Join-Path (Get-Location) 'apps/api')"
uv run uvicorn app.main:app --reload
```

Run the separate evaluation worker in a second terminal, using the same
repository, database settings, and encryption key:

```powershell
$env:PYTHONPATH = "$(Get-Location);$(Join-Path (Get-Location) 'apps/api')"
uv run python -m app.services.external_evaluation_worker
```

The API validates and inserts a durable queue record. The worker claims queued
jobs using PostgreSQL row locks, processes one job at a time, and renews a
time-limited lease while it runs. You can start additional worker processes
to execute multiple jobs concurrently; each process claims jobs independently.

Choose **Full evaluation** to score retrieval and generated answers, or
**Retrieval only** when the endpoint is being tested for evidence retrieval.
Start the run and keep the Evaluations page open. The page polls the persisted
job status and refreshes benchmark history when scoring finishes.

The benchmark cases and evidence annotations are stored with the queue record
in PostgreSQL. The raw JSONL and score report are written to `evals/runs`, so
completed runs appear alongside existing PolicyLens benchmark reports and can
be inspected using the current per-case diagnostics view.

Queued jobs survive API or worker restarts. If a worker dies while running a
job, another worker can reclaim it after its lease expires. Execution is
**at-least-once**, not exactly-once: a crash after calling the customer's RAG
endpoint but before recording completion can cause some cases to be called
again. A worker must use the same encryption key as the API to decrypt queued
bearer tokens. Keep the `evals/runs` directory on persistent storage.

## Verify worker crash recovery

The following is an intentional local failure-injection test. It force-stops a
worker while a demo RAG request is in flight. Use only the deterministic demo
service, never a production RAG endpoint.

1. Stop the normal worker with `Ctrl+C`. Keep PostgreSQL, the API, and the
   frontend running.
2. Stop the demo RAG server. Restart it with a 20-second delay for each query:

   ```powershell
   $env:POLICYLENS_DEMO_QUERY_DELAY_SECONDS = "20"
   uv run uvicorn examples.http_rag_demo.app:app --host 127.0.0.1 --port 8010
   ```

3. In the API/worker environment, use a 15-second lease for this test only.
   Submit a new evaluation from the UI while no worker is running, so the job
   remains queued. Use a 30-second request timeout because the demo delays
   each request by 20 seconds.

4. Start a test worker in a new PowerShell terminal. The command prints the
   actual Python worker PID so you can stop that exact process:

   ```powershell
   $env:PYTHONPATH = "$(Get-Location);$(Join-Path (Get-Location) 'apps/api')"
   $env:POLICYLENS_EXTERNAL_EVALUATION_LEASE_SECONDS = "15"
   uv run python -c "import os; print('WORKER_PID=' + str(os.getpid()), flush=True); from app.services.external_evaluation_worker import main; main()"
   ```

5. Wait until the worker logs `Claimed job ... attempt 1` and the demo
   terminal prints `Crash-recovery test delay`. Immediately force-stop the
   worker using the PID printed above:

   ```powershell
   Stop-Process -Id <WORKER_PID> -Force
   ```

   This is deliberately a hard process termination; `Ctrl+C` is not suitable
   because the worker handles SIGINT as a graceful stop request.

6. The job should remain `running` until its lease expires. Check the row's
   `lease_expires_at` in PostgreSQL. Do not edit the row manually. Once the
   lease is expired, start a replacement worker with the same 15-second
   setting:

   ```powershell
   $env:PYTHONPATH = "$(Get-Location);$(Join-Path (Get-Location) 'apps/api')"
   $env:POLICYLENS_EXTERNAL_EVALUATION_LEASE_SECONDS = "15"
   uv run python -m app.services.external_evaluation_worker
   ```

7. The replacement should log that it claimed the same job on **attempt 2**.
   It then reruns the benchmark from the beginning. After it succeeds, verify
   the job has `status=succeeded`, `attempt_count=2`, and the new run ID.

8. Stop the demo server, remove the delay setting, and restart the demo without
   the delay:

   ```powershell
   Remove-Item Env:POLICYLENS_DEMO_QUERY_DELAY_SECONDS -ErrorAction SilentlyContinue
   uv run uvicorn examples.http_rag_demo.app:app --host 127.0.0.1 --port 8010
   ```

The duplicate request during recovery is expected: this queue provides
**at-least-once** execution. The first worker may have reached the RAG endpoint
before it was terminated. The database's worker ID/lease check prevents the
old attempt from overwriting the replacement worker's result, but it cannot
undo an external HTTP request that already happened.

This is a local-development queue, not a hosted multi-tenant service.
Authenticated workspaces, secret-manager integration, network-isolated
execution, egress controls, and ownership checks are still required before
hosted use.


## Deployment readiness: currently blocked

The external runner is deliberately local-development-only. Do not enable it
in staging or production. The runtime environment defaults to `production`;
the local `.env.example` explicitly selects `development`, while both
external-runner opt-ins default to `false`.

Before hosted execution is considered, the architecture still needs all of the
following:

1. **Authentication and authorization:** authenticated users, workspace
   membership checks, and ownership checks for every connection, job, and
   report. The current API does not provide tenant isolation for this workflow.
2. **Secret lifecycle:** store connection credentials in a secret manager or
   encrypted secret store, expose them only to the worker for the duration of a
   run, rotate/revoke them, and never persist tokens in logs or report metadata.
3. **Isolated outbound execution:** the local worker is a separate process,
   but it is not sandboxed. Hosted execution needs a dedicated sandbox or
   customer-side runner. Enforce egress policy outside the application process,
   block cloud metadata and internal control planes, validate every
   redirect/target, and defend against DNS rebinding. A one-time DNS check in
   the API is not sufficient SSRF protection.
4. **Multi-tenant orchestration controls:** cancellation, per-workspace
   concurrency limits, worker fleet observability/recovery, artifact ownership
   and retention, and per-tenant queue quotas. The local PostgreSQL queue and
   lease recovery are implemented, but they are not tenant-aware.
5. **Abuse and resource controls:** limits on runtime, response bytes, cases,
   total upload size, concurrency, and outbound bandwidth, plus audit logging
   and redaction.
6. **Operational controls:** authenticated health/administration endpoints,
   monitoring, backups, migrations, and a documented incident/credential
   revocation path.

The HTTP adapter currently refuses redirects and caps each endpoint response
at 10 MB. These are useful defense-in-depth controls, but they do not make a
shared server-side URL fetcher safe for hosted use. Keep the local-only gate
in place until the controls above are implemented and tested.
