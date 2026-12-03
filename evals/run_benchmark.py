
import argparse
import json
import re
import sys
import time
import unicodedata
from collections import defaultdict
from datetime import date, datetime, timezone
from pathlib import Path
from dataclasses import asdict

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
API_DIR = PROJECT_ROOT / "apps" / "api"
DATASET_DIR = PROJECT_ROOT / "evals" / "datasets" / "reliability_v1"
RUNS_DIR = PROJECT_ROOT / "evals" / "runs"

sys.path.insert(0, str(API_DIR))

from sqlalchemy import select

from app.core.config import get_settings
from app.db.session import SessionLocal
from app.models import Document, DocumentVersion
from app.services.answer import (
    GenerationProviderError,
    generate_grounded_answer_result,
    ProviderAttempt,
)
from app.services.retrieval import retrieve_chunks
from app.services.keyword_retrieval import retrieve_keyword_chunks
from app.services.keyword_phrase_retrieval import retrieve_keyword_phrase_chunks
from app.services.hybrid_retrieval import retrieve_hybrid_chunks


def serialize_provider_attempts(
    attempts: tuple[ProviderAttempt, ...],
) -> list[dict]:
    """Convert provider attempts into JSON-compatible dictionaries."""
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


def normalize_text(value: str) -> str:
    """Normalize text to make evidence quote matching less sensitive to punctuation."""
    value = unicodedata.normalize("NFKC", value).casefold()
    return re.sub(r"[^\w]+", " ", value).strip()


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
) -> tuple[dict, dict, dict]:

    database_rows = get_database_versions(db)

    document_metadata = {
        item["document_key"]: item
        for item in documents
    }

    version_by_id = {}
    version_metadata_by_key = {}
    version_key_by_db_id = {}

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

        document, version = matches[0]

        version_by_id[version_key] = version
        version_metadata_by_key[version_key] = dataset_version
        version_key_by_db_id[str(version.id)] = version_key

    if errors:
        details = "\n".join(f"- {error}" for error in errors)
        raise RuntimeError(
            "Could not map dataset versions:\n" + details
        )

    return (
        version_by_id,
        version_metadata_by_key,
        version_key_by_db_id,
    )


def match_chunk_to_evidence(
    chunk,
    version_key: str | None,
    evidence_by_version: dict,
) -> tuple[list[str], list[str], list[str]]:
    """
    Match retrieved content against manually annotated evidence.

    Returns:
      1. content_match_ids: exact quote matches in the correct version.
      2. metadata_verified_ids: quote matches with valid section and page.
      3. metadata_mismatch_ids: quote matches with section or page mismatch.

    Content matching determines retrieval relevance.
    Metadata verification independently evaluates provenance quality.
    """

    if version_key is None:
        return [], [], []

    content = normalize_text(chunk.content)

    section_values = chunk.section_path or []
    if not isinstance(section_values, list):
        section_values = [section_values]

    section_text = normalize_text(
        " ".join(str(value) for value in section_values)
    )

    page_values = chunk.page_numbers or []
    page_set = {str(value) for value in page_values}

    content_match_ids = []
    metadata_verified_ids = []
    metadata_mismatch_ids = []

    for evidence in evidence_by_version.get(version_key, []):
        quote = normalize_text(evidence["quote"])

        if not quote or quote not in content:
            continue

        evidence_id = evidence["evidence_id"]
        content_match_ids.append(evidence_id)

        expected_section = normalize_text(evidence["section"])

        section_matches = (
            expected_section in content
            or expected_section in section_text
            if expected_section
            else False
        )

        page_matches = (str(evidence["page_number"]) in page_set)

        if section_matches and page_matches:
            metadata_verified_ids.append(evidence_id)
        else:
            metadata_mismatch_ids.append(evidence_id)

    return (
        content_match_ids,
        metadata_verified_ids,
        metadata_mismatch_ids,
    )


def get_as_of_version_ids(
    case: dict,
    version_by_id: dict,
    version_metadata_by_key: dict,
) -> list:
    """
    Select the latest available revision for each document
    as of the test case's date.
    """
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
            latest_by_document[document_key] = (
                revision_date,
                version,
            )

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

        # 1. Load benchmark data.
        documents = load_jsonl(DATASET_DIR / "documents.jsonl")
        versions = load_jsonl(DATASET_DIR / "versions.jsonl")
        evidence = load_jsonl(DATASET_DIR / "evidence.jsonl")
        cases = load_jsonl(DATASET_DIR / "cases.jsonl")

        if args.limit_cases is not None:
            cases = cases[:args.limit_cases]
        
        print(f"Benchmark cases selected: {len(cases)}")
        
        # 2. Map dataset versions to their uploaded database versions.
        (
            version_by_id,
            version_metadata_by_key,
            version_key_by_db_id,
        ) = build_version_mapping(db, documents, versions)

        evidence_by_version = defaultdict(list)
        for item in evidence:
            evidence_by_version[item["version_key"]].append(item)

        settings = get_settings()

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

        with output_path.open("w", encoding="utf-8") as output:

            benchmark_version_ids = [
                version.id for version in version_by_id.values()
            ]
           
            # Select retrieval strategy.
            retrieval_functions = {
                "vector": retrieve_chunks,
                "keyword": retrieve_keyword_chunks,
                "keyword_phrase": retrieve_keyword_phrase_chunks,
                "hybrid": retrieve_hybrid_chunks,
            }
            
            retrieval_function = retrieval_functions[args.retriever]
                    
            for case_number, case in enumerate(cases, start=1):
                case_id = case["case_id"]
                question = case["question"]

                print(
                    f"[{case_number}/{len(cases)}] "
                    f"Running {case_id}..."
                )

                total_start = time.perf_counter()

                # 3. Retrieve across all indexed versions.
                retrieval_start = time.perf_counter()

                if args.temporal_filter:
                    case_version_ids = get_as_of_version_ids(
                        case,
                        version_by_id,
                        version_metadata_by_key,
                    )
                else:
                    case_version_ids = benchmark_version_ids

                retrieved = retrieval_function(
                    db=db,
                    query=question,
                    version_ids=case_version_ids,
                    limit=args.top_k,
                )

                retrieval_ms = (time.perf_counter() - retrieval_start) * 1000

                # 4. Prepare source context and record retrieved chunks.
                sources = []
                retrieved_chunks = []
                retrieved_evidence_ids = []

                for index, item in enumerate(retrieved, start=1):
                    chunk = item["chunk"]
                    document = item["document"]
                    version = item["version"]

                    db_version_id = str(version.id)
                    version_key = version_key_by_db_id.get(
                        db_version_id
                    )

                    (   matched_ids,
                        metadata_verified_ids,
                        metadata_mismatch_ids,
                    ) = match_chunk_to_evidence(
                        chunk,
                        version_key,
                        evidence_by_version,
                    )

                    retrieved_evidence_ids.extend(matched_ids)

                    revision_date = None
                    if version_key is not None:
                        revision_date = version_metadata_by_key[
                            version_key
                        ]["revision_date"]

                    label = version.version_label or "Unknown version"
                    if revision_date:
                        label += f" (revision date: {revision_date})"

                    sources.append({
                        "source_id": f"S{index}",
                        "document_title": document.title,
                        "version_label": label,
                        "pages": chunk.page_numbers,
                        "section": chunk.section_path,
                        "content": chunk.content,
                    })

                    retrieval_score = item.get("score")
                    
                    if retrieval_score is None and item.get("distance") is not None:
                        retrieval_score = 1.0 - item["distance"]

                    retrieved_chunks.append({
                        "rank": index,
                        "chunk_id": str(chunk.id),
                        "document_title": document.title,
                        "database_version_id": db_version_id,
                        "version_key": version_key,
                        "version_label": version.version_label,
                        "revision_date": revision_date,
                        "pages": chunk.page_numbers,
                        "section": chunk.section_path,
                        "retrieval_score": (
                            round(retrieval_score, 6)
                            if retrieval_score is not None
                            else None
                        ),
                        "keyword_score": (
                            round(item["keyword_score"], 6)
                            if item.get("keyword_score") is not None
                            else None
                        ),
                        "phrase_score": (
                            round(item["phrase_score"], 6)
                            if item.get("phrase_score") is not None
                            else None
                        ),
                        "phrase_score_breakdown": {
                            phrase: round(float(score), 6)
                            for phrase, score in item.get(
                                "phrase_score_breakdown", {}
                            ).items()
                        },
                        "cosine_distance": (
                            round(item["distance"], 6)
                            if item.get("distance") is not None
                            else None
                        ),
                        "matched_evidence_ids": matched_ids,
                        "metadata_verified_evidence_ids": metadata_verified_ids,
                        "metadata_mismatch_evidence_ids": metadata_mismatch_ids,
                        "content": chunk.content,
                    })

                # 5. Generate an answer, unless this is a retrieval-only run.
                generation_ms = None if args.retrieval_only else 0.0
                generation_error = None
                generation_provider = None
                generation_model = None
                generation_finish_reason = None
                provider_attempts = []
                
                if args.retrieval_only:
                    answer = None
                    answer_status = "skipped_retrieval_only"
                
                elif not sources:
                    answer = (
                        "I couldn't find sufficient evidence in the "
                        "uploaded documents to answer this question."
                    )
                    answer_status = "abstained_no_retrieved_chunks"
                
                else:
                    generation_question = (
                        f"Answer this question as of "
                        f"{case['as_of_date']}. Use the supplied "
                        f"version revision dates when deciding which "
                        f"evidence is applicable.\n\n"
                        f"Question: {question}"
                    )
                
                    generation_start = time.perf_counter()
                
                    try:
                        generation_result = generate_grounded_answer_result(
                            question=generation_question,
                            sources=sources,
                        )
                        
                        answer = generation_result.text
                        generation_provider = generation_result.provider
                        generation_model = generation_result.model
                        generation_finish_reason = generation_result.finish_reason
                        provider_attempts = serialize_provider_attempts(
                            generation_result.provider_attempts
                        )

                        answer_status = "generated"
                
                    except GenerationProviderError as exc:
                        answer = None
                        answer_status = "generation_failed"
                        generation_error = str(exc)
                        provider_attempts = serialize_provider_attempts(
                            exc.provider_attempts
                        )
                        print(f"  Generation failed: {generation_error}")
                
                    finally:
                        generation_ms = (
                            time.perf_counter() - generation_start
                        ) * 1000
                
                total_ms = (time.perf_counter() - total_start) * 1000

                # Preserve retrieval order while removing duplicates.
                retrieved_evidence_ids = list(dict.fromkeys(retrieved_evidence_ids))

                gold_ids = set(case["gold_evidence_ids"])
                stale_ids = set(case["stale_evidence_ids"])
                retrieved_ids = set(retrieved_evidence_ids)

                # 6. Save the complete result for later scoring.
                result = {
                    "run_id": run_id,
                    "case": {
                        "case_id": case_id,
                        "question": question,
                        "as_of_date": case["as_of_date"],
                        "answerable": case["answerable"],
                        "expected_answer": case.get("expected_answer"),
                        "expected_version_keys": case.get(
                            "expected_version_keys", []
                        ),
                        "gold_evidence_ids": case.get(
                            "gold_evidence_ids", []
                        ),
                        "stale_evidence_ids": case["stale_evidence_ids"],
                    },
                    "system": {
                        "retrieval_only": args.retrieval_only,
                        "retrieval_method": args.retriever,
                        "top_k": args.top_k,
                        "temporal_filter_applied": args.temporal_filter,
                        "embedding_model": settings.embedding_model,
                        "configured_generation_model": (
                            settings.generation_model
                        ),
                        "configured_fallback_model": (
                            settings.openrouter_model
                        ),
                        "temperature": 0.2,
                    },
                    "retrieval": {
                        "retrieved_chunks": retrieved_chunks,
                        "retrieved_evidence_ids": retrieved_evidence_ids,
                        "gold_evidence_found": bool(
                            gold_ids & retrieved_ids
                        ),
                        "stale_evidence_found": bool(
                            stale_ids & retrieved_ids
                        ),
                    },
                    "generation": {
                        "status": answer_status,
                        "answer": answer,
                        "provider": generation_provider,
                        "model": generation_model,
                        "finish_reason": generation_finish_reason,
                        "provider_attempts": provider_attempts,
                        "error": generation_error,
                    },
                    "timing_ms": {
                        "retrieval": round(retrieval_ms, 2),
                        "generation": (
                            round(generation_ms, 2)
                            if generation_ms is not None
                            else None
                        ),
                        "total": round(total_ms, 2),
                    },
                }

                output.write(json.dumps(result, ensure_ascii=False) + "\n")
                output.flush()

                print(f"  Retrieved chunks: {len(retrieved_chunks)}")
                print(f"  Answer status: {answer_status}")
                print(f"  Gold evidence found: {bool(gold_ids & retrieved_ids)}")
                print(f"  Stale evidence found: {bool(stale_ids & retrieved_ids)}")
                print(f"  Total time: {total_ms:.2f} ms\n")

        print("========== BENCHMARK COMPLETE ==========")
        print(f"Results saved to: {output_path}")
        print("========================================")


if __name__ == "__main__":
    main()
