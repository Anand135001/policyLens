import argparse
import json
import sys
from datetime import date, datetime, timezone
from pathlib import Path
from dataclasses import asdict

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
API_DIR = PROJECT_ROOT / "apps" / "api"
DATASET_DIR = PROJECT_ROOT / "evals" / "datasets" / "reliability_v1"
RUNS_DIR = PROJECT_ROOT / "evals" / "runs"

# Make both project packages importable when running this file directly.
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(API_DIR))

from sqlalchemy import select

from app.core.config import get_settings
from app.db.session import SessionLocal
from app.models import Document, DocumentVersion
from app.services.answer import ProviderAttempt

from evals.adapters.policylens import PolicyLensAdapter
from evals.engine.runner import run_benchmark


def serialize_provider_attempts(
    attempts: tuple[ProviderAttempt, ...],
) -> list[dict]:
    """Convert provider attempts into JSON-compatible dictionaries.

    Kept in this module for backwards compatibility with existing callers
    and tests that import it from evals.run_benchmark.
    """
    return [asdict(attempt) for attempt in attempts]


def load_jsonl(path: Path) -> list[dict]:
    """Load a JSONL file: one JSON object per line."""
    records = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {path}, line {line_number}: {exc}"
                ) from exc

    return records


def get_database_versions(db) -> list[tuple]:
    """Return every document and its uploaded versions."""
    statement = (
        select(Document, DocumentVersion)
        .join(
            DocumentVersion,
            DocumentVersion.document_id == Document.id,
        )
        .order_by(Document.title, DocumentVersion.version_label)
    )

    return db.execute(statement).all()


def print_database_versions(db) -> None:
    """Show uploaded versions and their original PDF paths."""
    rows = get_database_versions(db)

    print("\n========== DATABASE VERSIONS ==========")

    if not rows:
        print("No uploaded document versions found.")
    else:
        for document, version in rows:
            pdf_path = (
                PROJECT_ROOT / version.storage_path
                if version.storage_path
                else None
            )

            print(f"\nDocument: {document.title}")
            print(f"Document ID: {document.id}")
            print(f"Version label: {version.version_label!r}")
            print(f"Version ID: {version.id}")
            print(f"Source URL: {version.source_url}")
            print(f"PDF path: {pdf_path}")
            print(
                f"PDF exists: "
                f"{pdf_path.is_file() if pdf_path else False}"
            )

    print("\n=======================================")


def build_version_mapping(
    db,
    documents: list[dict],
    dataset_versions: list[dict],
) -> tuple[dict, dict]:
    """Map benchmark version keys to the corresponding database versions."""
    database_rows = get_database_versions(db)

    document_metadata = {
        item["document_key"]: item
        for item in documents
    }

    version_by_id = {}
    version_metadata_by_key = {}
    errors = []

    for dataset_version in dataset_versions:
        version_key = dataset_version["version_key"]
        document_key = dataset_version["document_key"]

        if document_key not in document_metadata:
            errors.append(
                f"{version_key}: unknown document_key {document_key}"
            )
            continue

        document_info = document_metadata[document_key]

        expected_title = document_info.get(
            "database_title",
            document_info["title"],
        ).strip()

        expected_label = dataset_version.get(
            "database_version_label",
            version_key,
        ).strip()

        matches = [
            (document, version)
            for document, version in database_rows
            if (document.title or "").strip().casefold()
            == expected_title.casefold()
            and (version.version_label or "").strip().casefold()
            == expected_label.casefold()
        ]

        if len(matches) != 1:
            errors.append(
                f"{version_key}: expected exactly one database match, "
                f"found {len(matches)}. "
                f"Required title={expected_title!r}, "
                f"label={expected_label!r}."
            )
            continue

        _, version = matches[0]

        version_by_id[version_key] = version
        version_metadata_by_key[version_key] = dataset_version

    if errors:
        details = "\n".join(f"- {error}" for error in errors)
        raise RuntimeError(
            "Could not map dataset versions:\n" + details
        )

    return version_by_id, version_metadata_by_key


def get_as_of_version_ids(
    case: dict,
    version_by_id: dict,
    version_metadata_by_key: dict,
) -> list:
    """Select the latest available revision for each document as of a date."""
    as_of_date = date.fromisoformat(case["as_of_date"])
    latest_by_document = {}

    for version_key, version in version_by_id.items():
        metadata = version_metadata_by_key[version_key]
        revision_date = date.fromisoformat(metadata["revision_date"])

        # A revision cannot be used before its recorded date.
        if revision_date > as_of_date:
            continue

        document_key = metadata["document_key"]
        current = latest_by_document.get(document_key)

        if current is None or revision_date > current[0]:
            latest_by_document[document_key] = (revision_date, version)

    return [
        version.id
        for _, version in latest_by_document.values()
    ]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the PolicyLens retrieval benchmark."
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of chunks to retrieve per question (default: 5).",
    )
    parser.add_argument(
        "--list-versions",
        action="store_true",
        help="List document versions currently stored in PostgreSQL.",
    )
    parser.add_argument(
        "--temporal-filter",
        action="store_true",
        help="Retrieve only the latest version available as of each case date.",
    )
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Evaluate retrieval without calling an LLM provider.",
    )
    parser.add_argument(
        "--retriever",
        choices=[
            "vector",
            "keyword",
            "keyword_phrase",
            "hybrid",
        ],
        default="vector",
        help="Retrieval strategy to benchmark.",
    )
    parser.add_argument(
        "--limit-cases",
        type=int,
        default=None,
        help="Run only the first N benchmark cases (default: all cases).",
    )

    args = parser.parse_args()

    if args.top_k < 1:
        raise ValueError("--top-k must be at least 1")

    if args.limit_cases is not None and args.limit_cases < 1:
        raise ValueError("--limit-cases must be at least 1")

    RUNS_DIR.mkdir(parents=True, exist_ok=True)

    with SessionLocal() as db:
        if args.list_versions:
            print_database_versions(db)
            return

        # 1. Load the benchmark dataset.
        documents = load_jsonl(DATASET_DIR / "documents.jsonl")
        versions = load_jsonl(DATASET_DIR / "versions.jsonl")
        evidence = load_jsonl(DATASET_DIR / "evidence.jsonl")
        cases = load_jsonl(DATASET_DIR / "cases.jsonl")

        if args.limit_cases is not None:
            cases = cases[:args.limit_cases]

        # 2. Resolve benchmark version keys to PolicyLens database versions.
        version_by_id, version_metadata_by_key = build_version_mapping(
            db,
            documents,
            versions,
        )

        settings = get_settings()

        benchmark_version_ids = [
            version.id for version in version_by_id.values()
        ]

        version_metadata_by_id = {
            str(version_by_id[version_key].id): version_metadata_by_key[
                version_key
            ]
            for version_key in version_by_id
        }

        def resolve_versions(as_of_date: date) -> list:
            return get_as_of_version_ids(
                {"as_of_date": as_of_date.isoformat()},
                version_by_id,
                version_metadata_by_key,
            )

        # 3. Configure the PolicyLens-specific adapter.
        adapter = PolicyLensAdapter(
            db=db,
            retriever=args.retriever,
            top_k=args.top_k,
            version_ids=(
                None if args.temporal_filter else benchmark_version_ids
            ),
            version_resolver=(
                resolve_versions if args.temporal_filter else None
            ),
            temporal_filter=args.temporal_filter,
            retrieval_only=args.retrieval_only,
            version_metadata_by_id=version_metadata_by_id,
        )

        print("\n========== POLICYLENS BENCHMARK ==========")
        mode_label = (
            "retrieval-only"
            if args.retrieval_only
            else "retrieval + grounded generation"
        )
        print(f"System: {args.retriever.title()} {mode_label}")
        print(f"Cases: {len(cases)}")
        print(f"Top K: {args.top_k}")
        print(
            "Temporal retrieval filter: "
            + ("APPLIED" if args.temporal_filter else "NOT applied")
        )
        print("==========================================\n")

        run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        output_path = RUNS_DIR / f"{args.retriever}_{run_id}.jsonl"

        # 4. Delegate generic execution and result writing to the engine.
        system_metadata = {
            "retrieval_only": args.retrieval_only,
            "retrieval_method": args.retriever,
            "top_k": args.top_k,
            "temporal_filter_applied": args.temporal_filter,
            "embedding_model": settings.embedding_model,
            "configured_generation_model": settings.generation_model,
            "configured_fallback_model": settings.openrouter_model,
            "temperature": 0.2,
        }

        run_benchmark(
            adapter,
            cases,
            evidence,
            output_path,
            run_id=run_id,
            system_metadata=system_metadata,
        )


if __name__ == "__main__":
    main()
