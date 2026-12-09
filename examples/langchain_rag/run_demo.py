"""Run the LangChain RAG application through the PolicyLens benchmark engine.

Run from the repository root:
    uv run python -m examples.langchain_rag.run_demo
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path

from dotenv import load_dotenv

from evals.engine.runner import run_benchmark
from examples.langchain_rag.adapter import LangChainRAGAdapter
from examples.langchain_rag.demo_data import CASES, CORPUS, EVIDENCE
from examples.langchain_rag.service import LangChainRAGApplication


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUNS_DIR = PROJECT_ROOT / "evals" / "runs"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate the example LangChain RAG application with PolicyLens."
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=2,
        help="Number of passages to return per question (default: 2).",
    )
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Skip Gemini answer generation; retrieval still uses Gemini embeddings.",
    )
    parser.add_argument(
        "--limit-cases",
        type=int,
        default=None,
        help="Run only the first N demo cases.",
    )
    parser.add_argument(
        "--request-timeout",
        type=float,
        default=float(os.getenv("LANGCHAIN_REQUEST_TIMEOUT_SECONDS", "120")),
        help="Maximum seconds for one Gemini generation request (default: 120).",
    )
    parser.add_argument(
        "--minimum-similarity",
        type=float,
        default=float(os.getenv("LANGCHAIN_MINIMUM_SIMILARITY", "0.15")),
        help="Minimum cosine-similarity score for a passage (default: 0.15).",
    )
    return parser


def main() -> None:
    load_dotenv(PROJECT_ROOT / ".env")

    parser = build_parser()
    args = parser.parse_args()

    if args.top_k < 1:
        parser.error("--top-k must be at least 1.")
    if args.limit_cases is not None and args.limit_cases < 1:
        parser.error("--limit-cases must be at least 1.")
    if args.request_timeout <= 0:
        parser.error("--request-timeout must be greater than 0.")
    if not 0.0 <= args.minimum_similarity <= 1.0:
        parser.error("--minimum-similarity must be between 0 and 1.")

    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        parser.error(
            "Gemini API key not found. Add GEMINI_API_KEY to the repository "
            "root .env file. Do not commit the key."
        )

    embedding_model = os.getenv(
        "LANGCHAIN_EMBEDDING_MODEL",
        "gemini-embedding-2",
    )
    chat_model_name = os.getenv(
        "LANGCHAIN_CHAT_MODEL",
        "gemini-3.8-flash",
    )

    application = LangChainRAGApplication.from_gemini(
        documents=CORPUS,
        api_key=api_key,
        embedding_model=embedding_model,
        chat_model_name=chat_model_name,
        generate_answers=not args.retrieval_only,
        top_k=args.top_k,
        minimum_similarity=args.minimum_similarity,
        request_timeout_seconds=args.request_timeout,
    )

    adapter = LangChainRAGAdapter(
        application,
        top_k=args.top_k,
        retrieval_only=args.retrieval_only,
    )

    cases = CASES[: args.limit_cases] if args.limit_cases else CASES
    RUNS_DIR.mkdir(parents=True, exist_ok=True)

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    output_path = RUNS_DIR / f"langchain_rag_{run_id}.jsonl"

    print("\n========== LANGCHAIN RAG DEMO ==========")
    print(f"Cases: {len(cases)}")
    print(f"Top K: {args.top_k}")
    print(f"Embedding model: {embedding_model}")
    print(
        "Generation: "
        + ("disabled (retrieval-only)" if args.retrieval_only else chat_model_name)
    )
    print("Temporal version selection: enabled")
    print("SDK automatic retries: disabled for diagnostics (one request)")
    print(f"Generation request timeout: {args.request_timeout:.0f}s")
    print("========================================\n")

    run_benchmark(
        adapter=adapter,
        cases=cases,
        evidence=EVIDENCE,
        output_path=output_path,
        run_id=run_id,
        system_metadata={
            "system_name": "LangChain RAG demo",
            "framework": "LangChain",
            "retrieval_only": args.retrieval_only,
            "retrieval_method": "langchain_in_memory_vector_store",
            "embedding_model": embedding_model,
            "generation_model": (
                None if args.retrieval_only else chat_model_name
            ),
            "top_k": args.top_k,
            "temporal_filter_applied": True,
            "minimum_similarity": args.minimum_similarity,
            "provider_retry_policy": "single_attempt_diagnostic",
            "generation_request_timeout_seconds": args.request_timeout,
            "dataset": "synthetic_employee_handbook_demo",
        },
    )

    print(
        "\nScore this run with:\n"
        f"uv run python evals/score_benchmark.py "
        f"--input {output_path.relative_to(PROJECT_ROOT)} --top-k {args.top_k}"
    )


if __name__ == "__main__":
    main()
