# LangChain RAG integration demo

This example is a separate RAG application built with LangChain. It connects to the generic PolicyLens benchmark runner through `LangChainRAGAdapter`.

It is deliberately isolated from the PostgreSQL-backed PolicyLens application. It does not import PolicyLens API services or read the PolicyLens database.

## What is included

- LangChain `Document` objects to represent source passages and metadata.
- LangChain `InMemoryVectorStore` for vector similarity retrieval.
- Gemini embeddings through `GoogleGenerativeAIEmbeddings`.
- A LangChain prompt/model chain using `ChatPromptTemplate` and `ChatGoogleGenerativeAI`.
- Version-aware retrieval: for each document, the app selects the newest revision available on the case's `as_of_date`.
- A PolicyLens adapter that maps passages, version metadata, answers and `[S1]` citations into `RAGResponse`.
- A small synthetic employee-handbook benchmark with four cases, including an unanswerable question and two handbook revisions.

This is an integration example, not a production RAG service or a meaningful comparison benchmark.

## Prerequisites

- Python 3.12, matching the PolicyLens project.
- The PolicyLens repository checked out locally.
- A Gemini API key.
- Network access to the Gemini API.

## Install the optional LangChain dependencies

From the PolicyLens repository root, add the LangChain packages to an optional dependency extra:

~~~powershell
uv add --optional langchain langchain-core langchain-google-genai
~~~

This updates `pyproject.toml` and `uv.lock`. Review those dependency changes before committing them. Then synchronize the environment:

~~~powershell
uv sync --group dev --extra langchain
~~~

## Configure Gemini

The demo loads the repository-root `.env` file. Add this line to the existing file:

~~~dotenv
GEMINI_API_KEY=your_gemini_api_key
~~~

Do not paste your real API key into source code or commit `.env`.

Optional model settings:

~~~dotenv
LANGCHAIN_EMBEDDING_MODEL=gemini-embedding-2
LANGCHAIN_CHAT_MODEL=gemini-3.8-flash
LANGCHAIN_MINIMUM_SIMILARITY=0.15
LANGCHAIN_REQUEST_TIMEOUT_SECONDS=120
~~~

The defaults use Gemini Embedding 2 and Gemini 3.8 Flash. You can override the model IDs with environment variables if your account does not have access to those models.

## Run the benchmark

From the repository root, run the full RAG flow (retrieval plus Gemini generation):

~~~powershell
uv run python -m examples.langchain_rag.run_demo
~~~

To test retrieval without making chat-model generation calls:

~~~powershell
uv run python -m examples.langchain_rag.run_demo --retrieval-only
~~~

Retrieval-only mode still calls Gemini Embeddings to vectorize documents and questions, so it still requires a Gemini API key and network access.

Useful options:

~~~powershell
uv run python -m examples.langchain_rag.run_demo --top-k 2
uv run python -m examples.langchain_rag.run_demo --limit-cases 1
uv run python -m examples.langchain_rag.run_demo --minimum-similarity 0.20
~~~

The benchmark runner prints the generated JSONL path and the exact scoring command. The output file is saved under `evals/runs/`.

Score the generated run:

~~~powershell
uv run python evals/score_benchmark.py --input evals/runs/<generated_file>.jsonl --top-k 2
~~~

Replace the placeholder with the path printed by the benchmark command.

## How the connection works

1. PolicyLens sends a standardized `RAGRequest` to `LangChainRAGAdapter`.
2. The adapter calls the independent LangChain application.
3. LangChain retrieves passages from its in-memory vector store.
4. The application filters out revisions that were not available on the question's `as_of_date`.
5. Gemini generates an answer using only the returned passages and is instructed to cite them as `[S1]`, `[S2]`, and so on.
6. The adapter maps each returned passage into `RetrievedContext` and resolves each answer citation to the matching context ID.
7. PolicyLens's generic runner matches the passages against the demo's annotated evidence and writes JSONL results. The existing scorer calculates the benchmark metrics.

## Gemini request diagnostics

The demo configures the chat model with `thinking_level="low"`, one SDK request attempt (`max_retries=1` in `langchain-google-genai` 4.5.4), and a 120-second request timeout by default. In this connector version, setting `max_retries=1` disables the SDK's automatic retry loop; this is intentional for the diagnostic demo so a quota response is surfaced instead of being hidden behind repeated waits. The timeout can be changed with `LANGCHAIN_REQUEST_TIMEOUT_SECONDS` or `--request-timeout`.

When Gemini returns a recognizable error, the benchmark result records the error category, HTTP status code, whether the error is generally retryable, and any `retry_delay` hint included by the provider. The example does not automatically sleep and retry: after a 429 response, wait for the suggested interval (or the time shown by Google) before running it again. This keeps benchmark timing interpretable and avoids repeatedly hitting a known quota limit.

This one-attempt policy is intended for debugging the integration, not as a universal production retry policy. A production deployment should implement a bounded retry policy that respects the provider's suggested delay and an overall time budget.

## Important limitations

- The employee-handbook corpus is synthetic and tiny. It exists only to exercise the integration.
- `InMemoryVectorStore` is volatile: data is rebuilt at application startup and is not persisted.
- The example uses a similarity threshold and a simple latest-revision rule suitable for this fixture; production version policies may be more complicated.
- The example's answer evaluation uses PolicyLens's existing expected-answer phrase matching. Citation coverage does not prove that every answer claim is logically entailed by its citation.
- Gemini API latency, availability, quotas and model behavior affect end-to-end results.
- Do not compare this synthetic demo's scores with the PM-KISAN benchmark results or present them as production quality measurements.
