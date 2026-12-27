# External HTTP RAG demo

This is a small, deterministic RAG service that runs independently from the PolicyLens API and PostgreSQL database. It implements the PolicyLens HTTP request/response contract and is designed for a repeatable end-to-end demonstration. It does not require a Gemini/OpenAI key.

## Terminal 1: start the demo RAG application

From the repository root:

~~~powershell
uv sync --group dev
uv run uvicorn examples.http_rag_demo.app:app --host 127.0.0.1 --port 8010
~~~

The demo endpoint is http://127.0.0.1:8010/query; its health endpoint is http://127.0.0.1:8010/health.

## Terminal 2: validate and evaluate it

From the repository root:

~~~powershell
uv run python -m evals connect test --config examples/http_rag_demo/policylens.toml
uv run python -m evals eval run --config examples/http_rag_demo/policylens.toml
~~~

The CLI writes raw JSONL and scored JSON files under evals/runs/. The existing PolicyLens Evaluations API/dashboard can read score files from that directory when the API is running against the same checkout.

To rescore the latest run:

~~~powershell
uv run python -m evals eval report --config examples/http_rag_demo/policylens.toml
~~~

## Demonstrate stale-version detection

Stop the server. In PowerShell, set the demo failure switch and restart it:

~~~powershell
$env:POLICYLENS_DEMO_STALE_MODE = "1"
uv run uvicorn examples.http_rag_demo.app:app --host 127.0.0.1 --port 8010
~~~

Run the evaluation again in Terminal 2. For the 2025 question, the deliberately flawed RAG service now returns its 2024 chunk. PolicyLens should record stale evidence for that case. Reset the mode by stopping the server and running:

~~~powershell
Remove-Item Env:POLICYLENS_DEMO_STALE_MODE
~~~

Then restart the server normally.

## Demonstrate worker crash recovery

The demo server can add a delay to each query so a worker can be stopped while
a request is in flight. This setting is disabled by default and is bounded to
30 seconds.

In the demo server terminal:

~~~powershell
$env:POLICYLENS_DEMO_QUERY_DELAY_SECONDS = "20"
uv run uvicorn examples.http_rag_demo.app:app --host 127.0.0.1 --port 8010
~~~

Use the worker crash/recovery procedure in
[the external RAG UI guide](../../docs/external-rag-ui.md#verify-worker-crash-recovery)
to stop a worker during a delayed request and let a replacement reclaim the
expired lease. Reset the setting by stopping the demo server and removing the
environment variable before restarting it normally.

## What this demonstrates

- PolicyLens connects to an application through HTTP rather than taking over its vector store or model.
- Each benchmark case is sent as a question and as_of_date.
- The external application returns its actual retrieved passage, version metadata, answer, and citation mapping.
- The generic PolicyLens runner and scorer evaluate the returned data.
- A controlled stale-version defect can be introduced to show that the evaluator detects a failure, not just a successful happy path.

The service uses a tiny synthetic corpus and deterministic answer generation. Its scores are for integration demonstration only, not a meaningful measure of general RAG quality.
