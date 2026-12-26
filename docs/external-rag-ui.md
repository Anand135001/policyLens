# External RAG evaluation from the UI

The Evaluations page can connect to an existing HTTP RAG application and run
the PolicyLens benchmark engine against it. Your RAG application remains
outside PolicyLens; the API endpoint is called for each benchmark case.

## Enable the local workflow

This first UI runner is for local development only. It is not safe to expose
as a public hosted service: workspaces are not authenticated, jobs are held in
process memory, and execution is not isolated from the API process.

Copy the local environment template and keep these settings enabled only while
running PolicyLens locally:

```dotenv
POLICYLENS_ENVIRONMENT=development
POLICYLENS_EXTERNAL_EVALUATIONS_ENABLED=true
POLICYLENS_ALLOW_PRIVATE_RAG_ENDPOINTS=true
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
`Authorization: Bearer ...` header. It is not stored in the evaluation job
record; it is held in memory while the job is executing.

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

Choose **Full evaluation** to score retrieval and generated answers, or
**Retrieval only** when the endpoint is being tested for evidence retrieval.
Start the run and keep the Evaluations page open. The page polls the job status
and refreshes benchmark history when scoring finishes.

The raw JSONL and score report are written to `evals/runs`, so completed runs
appear alongside existing PolicyLens benchmark reports and can be inspected
using the current per-case diagnostics view.

Jobs are currently stored in API process memory. Restarting the API loses the
job-status record, although an artifact already written to `evals/runs` remains
on disk. Durable jobs, authenticated multi-user workspaces, and isolated
outbound execution are required before this workflow can be deployed as a
hosted service.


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
3. **Isolated outbound execution:** run evaluations in a separate worker or
   customer-side runner, not in the public API process. Enforce egress policy
   outside the application process, block cloud metadata and internal control
   planes, validate every redirect/target, and defend against DNS rebinding.
   A one-time DNS check in the API is not sufficient SSRF protection.
4. **Durable orchestration:** persistent job state, a queue, cancellation,
   worker leases/recovery, per-workspace concurrency limits, and artifact
   ownership/retention.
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
