# Connect and evaluate an external RAG application

PolicyLens can evaluate an existing RAG application without requiring it to move its documents, embeddings, vector database, or model into PolicyLens. The application exposes one HTTP endpoint; PolicyLens sends benchmark questions and evaluates the returned answer, retrieved passages, citations, and metadata.

The first external-connection workflow is CLI-based. It uses the existing generic evaluation engine and scorer.

## 1. Start with a benchmark project

From the PolicyLens repository root:

~~~powershell
uv sync --group dev
uv run python -m evals init --name customer-support-rag --directory ./customer-support-eval
~~~

This creates:

~~~text
customer-support-eval/
  policylens.toml
  benchmarks/default/
    documents.jsonl
    versions.jsonl
    cases.jsonl
    evidence.jsonl
~~~

Edit policylens.toml to point at your RAG API:

~~~toml
[project]
name = "customer-support-rag"

[connection]
type = "http"
endpoint = "http://127.0.0.1:8000/query"
timeout_seconds = 30
# Optional bearer authentication. Keep the token in an environment variable.
# bearer_token_env = "RAG_API_TOKEN"

[evaluation]
benchmark = "./benchmarks/default"
top_k = 5
mode = "full" # or "retrieval-only"

[output]
directory = "./evals/runs"
~~~

Paths are resolved relative to policylens.toml. You can also configure static headers under [connection.headers]. Use an environment placeholder for secrets, for example:

~~~toml
[connection.headers]
X-API-Key = "\${RAG_API_KEY}"
~~~

Set RAG_API_KEY in the environment before running the CLI. Do not store real credentials in the TOML file or commit them.

## 2. Implement the HTTP contract in your RAG application

The configured endpoint receives a JSON RAGRequest:

~~~json
{
  "case_id": "case-001",
  "question": "What is the refund period?",
  "as_of_date": "2025-06-01",
  "metadata": {
    "policylens": {
      "top_k": 5,
      "retrieval_only": false
    }
  }
}
~~~

It must return a JSON RAGResponse:

~~~json
{
  "answer": "Customers can request a refund within 30 days. [S1]",
  "retrieved_contexts": [
    {
      "context_id": "refund-policy-chunk-17",
      "text": "Customers can request a refund within 30 days of purchase.",
      "source_id": "refund-policy",
      "source_name": "Refund Policy",
      "document_key": "refund_policy",
      "version_key": "refund_policy_2025_01",
      "version_label": "January 2025",
      "revision_date": "2025-01-01",
      "page_numbers": [3],
      "section": "Refunds",
      "rank": 1,
      "score": 0.91
    }
  ],
  "citations": [
    {"citation_id": "S1", "context_id": "refund-policy-chunk-17"}
  ],
  "metadata": {
    "generation_status": "generated",
    "provider": "your-provider",
    "model": "your-model",
    "timing_ms": {"retrieval": 18.2, "generation": 420.5}
  }
}
~~~

The fields that matter most:

- retrieved_contexts must contain the passages returned by your actual retriever. Returning only the final answer is not sufficient for retrieval evaluation.
- context_id must be unique within one response and stable enough to map citations to returned passages.
- version_key must match the corresponding key in your benchmark's versions.jsonl and evidence.jsonl. This is required for evidence and temporal matching.
- revision_date, page_numbers, and section should describe the source passage accurately.
- Every structured citation's context_id should point to a context returned in the same response. Invalid citations are retained so the scorer can report them.
- Include metadata.timing_ms.retrieval and metadata.timing_ms.generation when your application can measure them. PolicyLens does not invent per-stage timings when they are unavailable.
- Set metadata.generation_status to generated, generation_failed, abstained_no_retrieved_chunks, or skipped_retrieval_only as appropriate.

The CLI sends top_k and retrieval_only in the namespaced metadata.policylens object. Your endpoint should honor these options. In retrieval-only mode, return contexts without invoking answer generation.

The request and response contract is framework-independent. Your endpoint can be implemented in FastAPI, Flask, Node.js, Go, or another HTTP server. The endpoint must accept POST JSON and return a JSON object matching the response schema.

## 3. Validate the connection and benchmark

Start your RAG application, then run:

~~~powershell
uv run python -m evals validate --config ./customer-support-eval/policylens.toml
uv run python -m evals connect test --config ./customer-support-eval/policylens.toml
~~~

The connection test sends a retrieval-only probe and checks reachability, HTTP success, JSON parsing, and response-schema validity.

The benchmark consists of JSONL files:

- documents.jsonl: stable document_key values and document descriptions.
- versions.jsonl: stable version_key, associated document_key, version label, and revision date.
- cases.jsonl: benchmark questions, as_of_date, answerability, expected answers/facts, and gold/stale evidence IDs.
- evidence.jsonl: evidence ID, version_key, exact supporting quote, section, and page number.

The CLI validates required fields, duplicate IDs, dates, evidence references, and version references before evaluation. Evidence annotations are supplied by the benchmark author; PolicyLens cannot infer ground truth from the RAG application's answer.

For a temporal evaluation, include old and new versions in versions.jsonl, annotate passages from each version in evidence.jsonl, and list the old evidence IDs in stale_evidence_ids for cases where they should no longer be used.

## 4. Run and inspect an evaluation

~~~powershell
uv run python -m evals eval run --config ./customer-support-eval/policylens.toml
~~~

The CLI writes a JSONL file containing one record per case, then runs the existing scorer and writes a sibling _scores.json report. To rescore the latest run later:

The score report also includes per-case diagnostics. Each case is marked as passed, failed, or not evaluated and includes structured explanations for stale/future evidence, version mismatches, missing gold evidence, answer/fact mismatches, citation issues, and generation failures. The CLI prints these explanations after the aggregate metrics; the detailed score JSON and evaluation detail API expose the same diagnostic fields.


~~~powershell
uv run python -m evals eval report --config ./customer-support-eval/policylens.toml
~~~

To score a particular run:

~~~powershell
uv run python -m evals eval report --config ./customer-support-eval/policylens.toml --input ./customer-support-eval/evals/runs/<run-file>.jsonl --top-k 5
~~~

To run without answer generation:

~~~powershell
uv run python -m evals eval run --config ./customer-support-eval/policylens.toml --mode retrieval-only
~~~

Current answer/fact checks use configured text alternatives; they are not a general semantic judge. Citation coverage confirms that citations resolve to retrieved gold evidence, not that the evidence logically entails every answer claim.

## 5. Local end-to-end demo

A deterministic HTTP RAG service and its annotated benchmark live in examples/http_rag_demo. It requires no LLM API key and includes a switch that deliberately returns a stale document version, making it useful for a repeatable demonstration of PolicyLens temporal checks.

## Security and network notes

- The CLI runs on the developer's machine and can reach a private/local RAG endpoint such as 127.0.0.1. The RAG endpoint does not need to be exposed to the public internet.
- Use HTTPS for remote endpoints and environment variables for credentials.
- The HTTP adapter does not follow redirects and limits each response body to 10 MB. It does not perform hidden retries. Provider and application retries should be controlled by the RAG service and reflected in its metadata.
- This CLI integration is intended to run against an endpoint the developer controls. Do not accept untrusted endpoint URLs in a shared server-side worker without adding SSRF protections, network egress controls, authentication, and tenant isolation. A one-time DNS lookup is not sufficient protection against DNS rebinding.

## Current scope

PolicyLens provides both the CLI workflow and a local-development UI workflow
for external HTTP RAG applications. The UI stores evaluation jobs and
benchmark annotations in PostgreSQL and executes them through a separate
lease-based worker process; see [the external RAG UI guide](external-rag-ui.md)
for local setup.

The Python RAGAdapter protocol and LangChain example remain available for
in-process integrations. The UI worker is not yet a hosted multi-tenant
execution service: authentication, workspace ownership, secret-manager
integration, sandboxing, and network egress isolation remain deployment
blockers.
