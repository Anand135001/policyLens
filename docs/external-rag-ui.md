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

\`\`\`dotenv
POLICYLENS_ENVIRONMENT=development
POLICYLENS_EXTERNAL_EVALUATIONS_ENABLED=true
POLICYLENS_ALLOW_PRIVATE_RAG_ENDPOINTS=true
\`\`\`

Restart the FastAPI process after changing environment variables. Do not set
the environment to \`staging\` or \`production\` to make this workflow available;
the API intentionally disables UI-based external execution outside
\`development\`.

The private-endpoint flag is for local targets such as
\`http://127.0.0.1:8000/query\`. Keep the API bound to your local machine and do
not expose it to the public internet while this flag is enabled.

## Connect an application

Open **Evaluations** and enter the HTTP endpoint that accepts the PolicyLens
request contract. The optional bearer token is sent as an
\`Authorization: Bearer ...\` header. It is not stored in the evaluation job
record; it is held in memory while the job is executing.

Select **Test connection**. PolicyLens sends one retrieval-only request using
the test question and checks that the response is a valid JSON
\`RAGResponse\`. A successful connection test confirms reachability and
response shape; it does not establish that the benchmark labels are correct.

The endpoint must accept a JSON object with \`case_id\`, \`question\`,
\`as_of_date\`, and \`metadata\`, and return the standardized response documented
in [the external RAG CLI guide](external-rag-cli.md).

## Upload benchmark annotations

Upload the four JSONL files used by the benchmark:

- \`documents.jsonl\`: document identities and metadata.
- \`versions.jsonl\`: version keys and revision dates.
- \`evidence.jsonl\`: evidence IDs, version keys, quoted text, sections and pages.
- \`cases.jsonl\`: questions, as-of dates, expected versions, gold/stale evidence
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

The raw JSONL and score report are written to \`evals/runs\`, so completed runs
appear alongside existing PolicyLens benchmark reports and can be inspected
using the current per-case diagnostics view.

Jobs are currently stored in API process memory. Restarting the API loses the
job-status record, although an artifact already written to \`evals/runs\` remains
on disk. Durable jobs, authenticated multi-user workspaces, and isolated
outbound execution are required before this workflow can be deployed as a
hosted service.
