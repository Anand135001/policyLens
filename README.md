# PolicyLens

[![PolicyLens CI](https://github.com/Anand135001/policyLens/actions/workflows/ci.yml/badge.svg)](https://github.com/Anand135001/policyLens/actions/workflows/ci.yml)

**Evaluate whether a retrieval-augmented generation (RAG) system retrieves the right evidence, respects document versions, and grounds its answers in that evidence.**

PolicyLens is a prototype evaluation framework for RAG applications that work with documents that change over time. It separates the evaluation engine from the RAG application being evaluated: an application connects through a small adapter contract and returns a standardized answer, retrieved passages, citations, and metadata.

> **Project status:** Research/prototype implementation. The repository includes a PostgreSQL-backed PolicyLens RAG application, a reusable evaluation engine, a World Bank Procurement Regulations benchmark dataset, and database-free external-RAG integration demos.

## Why PolicyLens?

A RAG system can retrieve a relevant passage but still use an outdated revision, answer without sufficient support, or cite a passage it did not retrieve. Traditional retrieval scores alone do not capture all of these failure modes.

PolicyLens evaluates a RAG system against benchmark cases and annotated evidence. Each case can specify an `as_of_date`, expected answerability, gold evidence, stale evidence, and optional expected facts. This makes it possible to test not only whether a passage was retrieved, but also whether the retrieved version was appropriate for the question's date.

## Core capabilities

- **Adapter-based integration:** connect a RAG application using the `RAGAdapter` protocol and the standard `RAGRequest` / `RAGResponse` schemas.
- **Evidence-aware retrieval evaluation:** match retrieved passages to annotated benchmark evidence using document-version metadata.
- **Temporal evaluation:** record stale or future revisions relative to a case's `as_of_date`; the PolicyLens adapter can select the latest available document version for that date when temporal filtering is enabled.
- **Multiple retrieval strategies:** the PolicyLens adapter exposes vector, keyword, keyword-phrase, and hybrid retrieval.
- **Answer and abstention evaluation:** score generated answers, unanswerable cases, and optional expected-fact annotations.
- **Per-case diagnostics:** explain stale/future evidence, version mismatches, missing gold evidence, answer/fact mismatches, citation problems, and generation failures in the score report and CLI output.
- **Citation evaluation:** preserve structured citations in benchmark results, map them to retrieved contexts, and detect citations that do not refer to a returned context. Older `[S1]`-style answer citations are also supported by the scorer.
- **Reproducible outputs:** write one JSON object per case to JSONL and produce a separate JSON score summary.

## Architecture

```mermaid
flowchart TD
    A[Benchmark dataset\nCases, versions, evidence] --> B[Generic evaluation runner]
    B --> C[RAGAdapter contract]
    C --> D[PolicyLens adapter]
    C --> E[External RAG adapter]
    D --> F[PolicyLens retrieval and generation]
    E --> G[Independent RAG application]
    F --> H[Standard RAGResponse]
    G --> H
    H --> I[Evidence matching and JSONL results]
    I --> J[Scoring and reliability report]
```

The generic runner depends on the adapter contract and standardized schemas, not on PolicyLens's PostgreSQL models or API services. The included `PolicyLensAdapter` is one implementation of that contract. The external demos provide other implementations backed by their own synthetic corpora.

### Adapter contract

An adapter must provide a `query()` method that accepts a `RAGRequest` and returns a `RAGResponse`:

```python
from evals.schemas.rag import RAGRequest, RAGResponse

class RAGAdapter:
    def query(self, request: RAGRequest) -> RAGResponse:
        ...
```

The protocol is structural: an external adapter does not need to inherit from a PolicyLens base class. It only needs to implement the expected method and return the standard response model.

Important fields:

| Type | Purpose |
|---|---|
| `RAGRequest.question` | User question sent to the RAG application |
| `RAGRequest.as_of_date` | Date against which the answer and document version should be evaluated |
| `RetrievedContext.context_id` | Stable ID for a returned passage |
| `RetrievedContext.version_key` | Benchmark version identifier used to map passages to annotated evidence |
| `RetrievedContext.rank` | 1-based position in the retrieval results |
| `Citation.context_id` | ID of the returned context supporting the citation |
| `RAGResponse.answer` | Generated answer, if generation was performed |
| `RAGResponse.citations` | Structured citations included by the RAG application |

**Integration requirement:** map each returned passage to the benchmark's canonical `version_key` where applicable. Each structured citation must refer to a `context_id` included in that same response. If an adapter cannot map a passage to benchmark evidence, the generic evaluator cannot credit that passage as a match to the annotated evidence.

## Repository layout

```text
apps/api/                 FastAPI application and PolicyLens services
  app/
    api/                  API routes
    core/                 Application configuration
    db/                   SQLAlchemy database setup
    services/             Retrieval, ingestion, and answer generation

evals/
  adapters/               Adapter protocol and PolicyLens adapter
  engine/                 Generic benchmark runner
  schemas/                Standard RAG request/response models
  datasets/reliability_v1/ Benchmark documents, versions, cases, evidence
  tests/                  Evaluation tests
  run_benchmark.py        PolicyLens database-backed benchmark CLI
  score_benchmark.py      Metrics and score report generation
  validate_dataset.py     Benchmark dataset validation
  runs/                   Generated benchmark JSONL and score files (ignored by Git)

examples/external_rag/    Database-free independent RAG integration demo
examples/langchain_rag/   LangChain RAG integration demo
infra/                    Infrastructure-related files
compose.yaml              PostgreSQL + pgvector service
pyproject.toml            Python dependencies and tool configuration
uv.lock                   Locked dependency versions
```

## Requirements

- Python **3.12** (the project declares `>=3.12,<3.13`)
- [uv](https://docs.astral.sh/uv/) for Python environment and dependency management
- Docker Engine / Docker Desktop for the PostgreSQL-backed application
- A Gemini or OpenRouter API key for provider-backed answer generation; retrieval-only runs and the external demo do not call an LLM provider

## Installation

From the repository root:

```powershell
uv sync --group dev
Copy-Item .env.example .env
```

Edit `.env` and set a local PostgreSQL password. Add provider credentials only when you intend to use provider-backed generation or other API operations that require them. Do not commit `.env` or API keys.

### Start PostgreSQL

The Compose file starts PostgreSQL with the pgvector extension image and publishes the database on `127.0.0.1:5432`:

```powershell
docker compose up -d db
```

The Compose service requires `POSTGRES_USER`, `POSTGRES_PASSWORD`, and `POSTGRES_DB` in `.env`. The example file supplies local development values; change the password before using the database beyond a disposable local environment.

### Apply database migrations

PostgreSQL must have the PolicyLens database schema before the API can use it.

Run the Alembic migrations from the API directory:

```powershell
Push-Location apps/api
uv run alembic upgrade head
Pop-Location
```

Verify the current migration revision:

```powershell
Push-Location apps/api
uv run alembic current
Pop-Location
```

### Start the API

From the repository root, make both the API package and the repository-level
`evals` package importable before starting Uvicorn.

PowerShell:

```powershell
$env:PYTHONPATH = "$(Get-Location);$(Join-Path (Get-Location) 'apps/api')"
uv run uvicorn app.main:app --reload
```

Bash:

```bash
PYTHONPATH=".:apps/api" uv run uvicorn app.main:app --reload
```

Open the interactive API documentation:

http://127.0.0.1:8000/docs

### Upload and process documents

Use the interactive API documentation to perform these operations:

1. **Create a document**

   `POST /api/v1/documents/`

   Example request:

   ```json
   {
     "title": "World Bank Procurement Regulations for IPF Borrowers",
     "issuing_authority": "World Bank",
     "document_type": "Procurement Regulations"
   }
   ```

2. **Upload a document version**

   `POST /api/v1/documents/{document_id}/versions`

   Upload the PDF using multipart form data. Supply a version label and optionally a source URL.

3. **Parse the document**

   `POST /api/v1/documents/{document_id}/versions/{version_id}/parse`

   Extracts PDF content and creates section-aware chunks.

4. **Generate embeddings**

   `POST /api/v1/documents/{document_id}/versions/{version_id}/embed`

   Generates vector embeddings for the document chunks. A Gemini API key is required.

Ensure the document titles and database version labels match the mappings configured in the benchmark dataset.

### Verify available document versions

```powershell
uv run python evals/run_benchmark.py --list-versions
```

## Quick start: database-free external RAG demo

The fastest way to see the adapter-based evaluation engine work is the included external RAG example. It has its own small employee-handbook corpus and lexical retriever. It does **not** use PolicyLens's PostgreSQL database, API services, or the main World Bank procurement benchmark dataset.

```powershell
uv run python -m examples.external_rag.run_demo
```

The runner prints the path to a generated file under `evals/runs/`, for example:

```text
evals/runs/external_rag_demo_<run_id>.jsonl
```

Score that run using the path printed by the command:

```powershell
uv run python evals/score_benchmark.py --input evals/runs/external_rag_demo_<run_id>.jsonl --top-k 2
```

The example contains four annotated cases: three answerable questions and one unanswerable question. It runs in retrieval-only mode, so answer-generation and citation-quality metrics are reported as unavailable. Its tiny toy corpus is an integration example, **not evidence of general RAG quality or a meaningful production benchmark**.

## LangChain integration example

A separate LangChain RAG application can be connected to the generic evaluation engine. It uses an in-memory vector store, Gemini embeddings, optional Gemini answer generation, temporal document-version selection, and a small synthetic benchmark.

See [the LangChain integration guide](examples/langchain_rag/README.md) for installation and run instructions. This is an integration demonstration, not a production system or part of the main World Bank procurement benchmark.

## Connect an external RAG over HTTP (CLI)

You can evaluate an existing RAG application without moving its documents, vector store, or model into PolicyLens. The first self-service integration is an HTTP endpoint plus the PolicyLens CLI.

From the repository root, initialize a connection project:

~~~powershell
uv run python -m evals init --name my-rag --directory ./my-rag-evaluation
~~~

Start your RAG API, edit the generated policylens.toml endpoint and benchmark annotations, then run:

~~~powershell
uv run python -m evals validate --config ./my-rag-evaluation/policylens.toml
uv run python -m evals connect test --config ./my-rag-evaluation/policylens.toml
uv run python -m evals eval run --config ./my-rag-evaluation/policylens.toml
uv run python -m evals eval report --config ./my-rag-evaluation/policylens.toml
~~~

The external API accepts the standard RAGRequest and returns answer text, retrieved contexts, citations, and metadata using the RAGResponse contract. The CLI invokes the existing generic evaluation runner and scorer; it does not create a second evaluation engine.

A complete deterministic HTTP integration demo (including a switch that deliberately returns stale evidence) is available in [examples/http_rag_demo](examples/http_rag_demo/README.md). See the [external RAG CLI guide](docs/external-rag-cli.md) for the response contract, authentication, benchmark format, and integration instructions.

The Evaluations page also includes a local-development UI workflow for connecting an external HTTP RAG endpoint, uploading benchmark annotations, and starting a persisted evaluation job. It uses PostgreSQL for the durable queue and a separate worker process to execute jobs. See [the external RAG UI guide](docs/external-rag-ui.md) for the migration, API, worker, and optional bearer-token encryption setup.

## Run the PolicyLens benchmark

These commands use the PolicyLens adapter and therefore require a working PostgreSQL database containing the expected document versions and benchmark corpus data.

First, inspect the versions available in the database:

```powershell
uv run python evals/run_benchmark.py --list-versions
```

Run the temporal-filtered vector retrieval benchmark without calling an LLM provider:

```powershell
uv run python evals/run_benchmark.py --retrieval-only --temporal-filter --retriever vector
```

The command writes a JSONL result file under `evals/runs/` and prints its location. Score that exact output file:

```powershell
uv run python evals/score_benchmark.py --input evals/runs/<generated_run_file>.jsonl --top-k 5
```

The `--input` value must be replaced with the path printed by the benchmark command.

### Current benchmark coverage

The maintained `reliability_v1` seed dataset currently includes:

- World Bank Procurement Regulations for IPF Borrowers, September 2023 — Fifth Edition.
- World Bank Procurement Regulations for IPF Borrowers, September 2025 — Seventh Edition.
- Initial coverage of approved selection methods for Goods, Works, and Non-Consulting Services.
- An unanswerable salary question as an initial abstention test.

This is a small seed dataset, not a comprehensive evaluation of the full regulations. The February 2025 Sixth Edition is not currently included, so the selected editions do not represent a complete version history.

### Available benchmark options

| Option | Description |
|---|---|
| `--top-k N` | Number of passages to retrieve per case (default: 5) |
| `--list-versions` | List document versions currently stored in PostgreSQL |
| `--temporal-filter` | Restrict retrieval to the latest version available as of each case date |
| `--retrieval-only` | Evaluate retrieval without calling an LLM provider |
| `--retriever vector` | Vector retrieval |
| `--retriever keyword` | Keyword retrieval |
| `--retriever keyword_phrase` | Keyword and phrase retrieval |
| `--retriever hybrid` | Hybrid retrieval |
| `--limit-cases N` | Run only the first N cases |

For generated-answer evaluation, omit `--retrieval-only` and configure a supported provider credential in `.env`. Generation-provider availability, quotas, and network access can affect end-to-end runs.

## Evaluation metrics

The scorer reports metrics where the run mode and benchmark annotations provide the required information.

| Metric | What it measures |
|---|---|
| Recall@K | Fraction of required gold evidence retrieved in the top K |
| Precision@K | Relevant retrieved chunks divided by K |
| MRR | Reciprocal rank of the first relevant retrieved chunk |
| Expected-answer match | Normalized expected-answer phrase appears in the generated answer |
| End-to-end answer success | Expected-answer match with generation failures counted as unsuccessful |
| Abstention accuracy | Whether an unanswerable case receives an explicit abstention or the no-context abstention status |
| Stale / future revision checks | Whether retrieved evidence is from a stale or future revision relative to the case date |
| Gold-evidence citation coverage | Whether at least one citation resolves to a retrieved chunk matched to gold evidence |
| Expected-fact coverage | Phrase-alternative coverage for cases annotated with expected facts |
| Non-truncated generation rate | Fraction of successful generations with a recognized finish reason that indicates a normal stop rather than a length limit; unknown finish reasons are excluded |

Some metrics are `N/A` in retrieval-only mode. Expected-answer and expected-fact checks use configured text/phrase matching; they are not a semantic judge of whether an answer is fully correct. Likewise, a normal generation stop means the provider did not report a length truncation; it does not prove that the answer is complete or factually correct.


### Per-case diagnostics

Each scored case includes a case_status value (passed, failed, or not_evaluated), a structured diagnostics list, and comparisons of expected versus retrieved versions and evidence. The CLI prints these case-level explanations after the aggregate metrics. The same fields are included in the _scores.json file and are available through the detailed evaluation API response.

Diagnostic codes include STALE_EVIDENCE, FUTURE_REVISION, VERSION_MISMATCH, EXPECTED_VERSION_NOT_RETRIEVED, MISSING_GOLD_EVIDENCE, ANSWER_MISMATCH, MISSING_EXPECTED_FACTS, GOLD_EVIDENCE_NOT_CITED, INVALID_CITATION, and GENERATION_FAILED. A warning such as NO_GOLD_EVIDENCE_ANNOTATION does not fail a case, but indicates that part of the evaluation could not be measured.

For answerable cases, an expected answer or gold-evidence annotation is needed for a meaningful pass/fail result. Retrieval-only runs do not judge generated answers, abstentions, or citations. These diagnostics explain the configured benchmark checks; they are not a semantic or entailment judge.

## Observed local runs

The following are recorded development results, not universal performance claims:

- **External toy demo:** a retrieval-only run over four toy cases reported Recall@2 **100%**, Precision@2 **50%**, and MRR **1.00**. This small example is intended to demonstrate integration and answerability annotations, not to compare production systems.

Results depend on the dataset, database contents, machine, retrieval configuration, and (for generation runs) provider behavior. Re-run the commands above to produce fresh results for your environment.

## Run tests

Run the complete test suite from the repository root:

```powershell
uv run python -m pytest -q
```

The evaluation tests cover adapter contracts, the database-free external demo, benchmark serialization, citation scoring, expected-fact matching, dataset validation, and related evaluation behavior. The test count may change as the project evolves.

## API development

The FastAPI application is located at `apps/api/app/main.py`. Once PostgreSQL is configured and the database schema is initialized, start the development server from the repository root:

From the repository root, make both the API package and the repository-level
`evals` package importable before starting Uvicorn.

PowerShell:

```powershell
$env:PYTHONPATH = "$(Get-Location);$(Join-Path (Get-Location) 'apps/api')"
uv run uvicorn app.main:app --reload
```

Bash:

```bash
PYTHONPATH=".:apps/api" uv run uvicorn app.main:app --reload
```

Useful endpoints:

- `GET /health` — application liveness check
- `GET /health/ready` — checks database connectivity
- `/docs` — interactive FastAPI documentation

## Limitations and interpretation

- PolicyLens is a prototype evaluation framework; benchmark results should be interpreted in the context of the annotated dataset and its coverage.
- The World Bank procurement benchmark is a finite, domain-specific seed dataset. High retrieval recall does not establish broad reliability across other domains or document collections.
- Expected-answer and expected-fact metrics rely on normalized text and configured phrase alternatives. They can miss correct paraphrases and can reward an answer that contains a phrase without fully satisfying the question.
- Citation coverage establishes that a citation resolves to a retrieved passage matched to gold evidence. It does not independently verify that the cited passage logically entails every claim in the answer.
- The external RAG demos are intentionally small and use synthetic employee-handbook data. They demonstrate integration, not production performance or generated-answer evaluation in every configuration.
- Provider errors, quotas, and model behavior can affect generation metrics independently of retrieval quality.

## Security and repository hygiene

- Keep `.env`, API keys, local uploads, and generated benchmark runs out of version control.
- `.gitignore` excludes `.env`, `uploads/`, and `evals/runs/`; review `git status` before committing.
- Never use real credentials in `.env.example`. It should contain placeholders only.
- The World Bank benchmark's source documents and annotations are separate from the synthetic employee-handbook corpora used by the external demos. Do not use the toy demos' metrics as results for the main benchmark.

## License

Original PolicyLens software in this repository is licensed under the MIT License. See the [LICENSE](LICENSE) file for the full terms.

The MIT License applies to original PolicyLens software; it does not grant permission to reuse third-party source documents or their copyrighted contents. The sources used for the World Bank procurement benchmark are listed in [DATASET_NOTICES.md](DATASET_NOTICES.md). Check the applicable source terms before reproducing or redistributing excerpts.
