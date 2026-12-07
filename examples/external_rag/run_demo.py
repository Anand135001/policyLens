"""Run the database-free external RAG adapter demonstration.

From the PolicyLens repository root:
    uv run python -m examples.external_rag.run_demo
"""

from datetime import datetime, timezone
from pathlib import Path

from evals.engine.runner import run_benchmark

from examples.external_rag.adapter import ExternalServiceAdapter
from examples.external_rag.demo_data import CASES, CORPUS, EVIDENCE
from examples.external_rag.service import StandaloneExternalRAGService


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUNS_DIR = PROJECT_ROOT / "evals" / "runs"


def main() -> None:
    # This is a separate application's own initialization. It does not open
    # PolicyLens's PostgreSQL database or import PolicyLens API services.
    external_application = StandaloneExternalRAGService(CORPUS)
    adapter = ExternalServiceAdapter(external_application, top_k=2)

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    output_path = RUNS_DIR / f"external_rag_demo_{run_id}.jsonl"

    run_benchmark(
        adapter=adapter,
        cases=CASES,
        evidence=EVIDENCE,
        output_path=output_path,
        run_id=run_id,
        system_metadata={
            "system_name": "Standalone external RAG demo",
            "retrieval_only": True,
            "retrieval_method": "external_lexical_demo",
            "top_k": 2,
            "temporal_filter_applied": True,
        },
    )


if __name__ == "__main__":
    main()
