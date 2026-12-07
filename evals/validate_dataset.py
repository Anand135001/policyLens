import json
from datetime import date
from pathlib import Path


DATASET_DIR = (
    Path(__file__).resolve().parent
    / "datasets"
    / "reliability_v1"
)

FILES = {
    "documents": "documents.jsonl",
    "versions": "versions.jsonl",
    "evidence": "evidence.jsonl",
    "cases": "cases.jsonl",
}


class DatasetValidationError(Exception):
    pass


def load_jsonl(filename: str) -> list[dict]:
    """Read JSONL and report malformed records."""
    path = DATASET_DIR / filename

    if not path.exists():
        raise DatasetValidationError(f"Missing file: {path}")

    records = []

    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        if not line.strip():
            continue

        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise DatasetValidationError(
                f"{filename}:{line_number}: Invalid JSON: {exc}"
            ) from exc

        if not isinstance(record, dict):
            raise DatasetValidationError(
                f"{filename}:{line_number}: Expected a JSON object."
            )

        records.append(record)

    if not records:
        raise DatasetValidationError(
            f"{filename}: File contains no records."
        )

    return records


def index_records(
    records: list[dict],
    key: str,
    filename: str,
) -> dict[str, dict]:
    """Build an index and reject missing or duplicate IDs."""
    indexed = {}

    for position, record in enumerate(records, start=1):
        identifier = record.get(key)

        if not isinstance(identifier, str) or not identifier.strip():
            raise DatasetValidationError(
                f"{filename}: Record {position} has no valid {key}."
            )

        if identifier in indexed:
            raise DatasetValidationError(
                f"{filename}: Duplicate {key}: {identifier}"
            )

        indexed[identifier] = record

    return indexed


def check_required(
    record: dict,
    fields: list[str],
    location: str,
):
    missing = [
        field for field in fields
        if field not in record
    ]

    if missing:
        raise DatasetValidationError(
            f"{location}: Missing fields: {missing}"
        )


def validate_expected_facts(
    case: dict,
    location: str,
) -> None:
    """Validate optional structured expected facts."""

    expected_facts = case.get("expected_facts")

    # Unanswerable cases cannot have required answer facts.
    if not case["answerable"]:
        if expected_facts not in (None, []):
            raise DatasetValidationError(
                f"{location}: Unanswerable cases cannot define "
                "expected_facts."
            )
        return

    # This field is optional for backward compatibility.
    if expected_facts is None:
        return

    if not isinstance(expected_facts, list) or not expected_facts:
        raise DatasetValidationError(
            f"{location}: expected_facts must be a non-empty list."
        )

    seen_fact_ids = set()

    for index, fact in enumerate(expected_facts, start=1):
        fact_location = f"{location}: expected_facts[{index}]"

        if not isinstance(fact, dict):
            raise DatasetValidationError(
                f"{fact_location} must be an object."
            )

        check_required(
            fact,
            ["fact_id", "description", "match_any"],
            fact_location,
        )

        for field in ["fact_id", "description"]:
            value = fact[field]

            if not isinstance(value, str) or not value.strip():
                raise DatasetValidationError(
                    f"{fact_location}: {field} must be a "
                    "non-empty string."
                )

        fact_id = fact["fact_id"].strip().casefold()

        if fact_id in seen_fact_ids:
            raise DatasetValidationError(
                f"{fact_location}: Duplicate fact_id: "
                f"{fact['fact_id']}."
            )

        seen_fact_ids.add(fact_id)

        match_any = fact["match_any"]

        if not isinstance(match_any, list) or not match_any:
            raise DatasetValidationError(
                f"{fact_location}: match_any must be "
                "a non-empty list."
            )

        seen_terms = set()

        for term in match_any:
            if not isinstance(term, str) or not term.strip():
                raise DatasetValidationError(
                    f"{fact_location}: match_any must contain "
                    "only non-empty strings."
                )

            normalized_term = " ".join(term.split()).casefold()

            if normalized_term in seen_terms:
                raise DatasetValidationError(
                    f"{fact_location}: Duplicate match term: {term}."
                )

            seen_terms.add(normalized_term)    


def parse_date(value: str, location: str) -> date:
    if not isinstance(value, str):
        raise DatasetValidationError(
            f"{location}: Date must be a string."
        )

    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise DatasetValidationError(
            f"{location}: Invalid date: {value}"
        ) from exc


def validate_dataset():
    # 1. Load files.
    documents = load_jsonl(FILES["documents"])
    versions = load_jsonl(FILES["versions"])
    evidence = load_jsonl(FILES["evidence"])
    cases = load_jsonl(FILES["cases"])

    # 2. Build indexes.
    document_index = index_records(
        documents, "document_key", FILES["documents"]
    )

    version_index = index_records(
        versions, "version_key", FILES["versions"]
    )

    evidence_index = index_records(
        evidence, "evidence_id", FILES["evidence"]
    )

    case_index = index_records(
        cases, "case_id", FILES["cases"]
    )

    # 3. Validate documents.
    for key, document in document_index.items():
        check_required(
            document,
            ["title", "issuing_authority", "jurisdiction"],
            f"Document {key}",
        )

    # 4. Validate versions.
    version_dates = {}

    for key, version in version_index.items():
        check_required(
            version,
            [
                "document_key",
                "revision_date",
                "source_url",
            ],
            f"Version {key}",
        )

        document_key = version["document_key"]

        if document_key not in document_index:
            raise DatasetValidationError(
                f"Version {key} references unknown document "
                f"{document_key}."
            )

        version_dates[key] = parse_date(
            version["revision_date"],
            f"Version {key}",
        )

        if not version["source_url"].startswith("https://"):
            raise DatasetValidationError(
                f"Version {key} must have an HTTPS source URL."
            )

        previous_key = version.get("follows_version_key")

        if previous_key is not None:
            if previous_key not in version_index:
                raise DatasetValidationError(
                    f"Version {key} references unknown previous "
                    f"version {previous_key}."
                )

            if (
                version_index[previous_key]["document_key"]
                != document_key
            ):
                raise DatasetValidationError(
                    f"Version {key} follows a version belonging "
                    "to a different document."
                )

    # 5. Validate evidence.
    for key, item in evidence_index.items():
        check_required(
            item,
            [
                "version_key",
                "section",
                "page_number",
                "quote",
                "fact_key",
                "fact_value",
            ],
            f"Evidence {key}",
        )

        if item["version_key"] not in version_index:
            raise DatasetValidationError(
                f"Evidence {key} references unknown version "
                f"{item['version_key']}."
            )

        if not isinstance(item["quote"], str) or not item["quote"].strip():
            raise DatasetValidationError(
                f"Evidence {key} has an empty quote."
            )

        if (
            type(item["page_number"]) is not int
            or item["page_number"] < 1
        ):
            raise DatasetValidationError(
                f"Evidence {key} has an invalid page number."
            )

    # 6. Validate benchmark cases.
    for key, case in case_index.items():
        check_required(
            case,
            [
                "question",
                "as_of_date",
                "answerable",
                "expected_version_keys",
                "gold_evidence_ids",
                "stale_evidence_ids",
                "failure_tags",
            ],
            f"Case {key}",
        )

        if not isinstance(case["answerable"], bool):
            raise DatasetValidationError(
                f"Case {key}: answerable must be boolean."
            )

        validate_expected_facts(case, f"Case {key}")

        query_date = parse_date(
            case["as_of_date"],
            f"Case {key}",
        )

        expected_versions = case["expected_version_keys"]
        gold_ids = case["gold_evidence_ids"]
        stale_ids = case["stale_evidence_ids"]

        if not all(
            isinstance(value, list)
            for value in [
                expected_versions,
                gold_ids,
                stale_ids,
                case["failure_tags"],
            ]
        ):
            raise DatasetValidationError(
                f"Case {key}: Version, evidence and failure "
                "references must be lists."
            )

        if len(set(expected_versions)) != len(expected_versions):
            raise DatasetValidationError(
                f"Case {key}: Duplicate expected versions."
            )

        if len(set(gold_ids)) != len(gold_ids):
            raise DatasetValidationError(
                f"Case {key}: Duplicate gold evidence IDs."
            )

        if len(set(stale_ids)) != len(stale_ids):
            raise DatasetValidationError(
                f"Case {key}: Duplicate stale evidence IDs."
            )

        if case["answerable"]:
            check_required(
                case,
                ["expected_answer"],
                f"Case {key}",
            )

            if not expected_versions or not gold_ids:
                raise DatasetValidationError(
                    f"Answerable case {key} needs expected "
                    "versions and gold evidence."
                )

        elif expected_versions or gold_ids:
            raise DatasetValidationError(
                f"Unanswerable case {key} must not define "
                "expected versions or gold evidence."
            )

        if set(gold_ids) & set(stale_ids):
            raise DatasetValidationError(
                f"Case {key}: Evidence cannot be both gold "
                "and stale."
            )

        for version_key in expected_versions:
            if version_key not in version_index:
                raise DatasetValidationError(
                    f"Case {key} references unknown version "
                    f"{version_key}."
                )

            if version_dates[version_key] > query_date:
                raise DatasetValidationError(
                    f"Case {key} expects version {version_key} "
                    "before its revision date."
                )

        for evidence_id in gold_ids + stale_ids:
            if evidence_id not in evidence_index:
                raise DatasetValidationError(
                    f"Case {key} references unknown evidence "
                    f"{evidence_id}."
                )

        for evidence_id in gold_ids:
            evidence_version = evidence_index[evidence_id]["version_key"]

            if evidence_version not in expected_versions:
                raise DatasetValidationError(
                    f"Case {key}: Gold evidence {evidence_id} "
                    "does not belong to an expected version."
                )

    # 7. Print summary.
    print("\n========== DATASET VALIDATION ==========")
    print(f"Documents: {len(documents)}")
    print(f"Versions:  {len(versions)}")
    print(f"Evidence:  {len(evidence)}")
    print(f"Cases:     {len(cases)}")
    print("Status: PASSED")
    print("========================================")


if __name__ == "__main__":
    try:
        validate_dataset()
    except DatasetValidationError as exc:
        print(f"\nDATASET VALIDATION FAILED: {exc}")
        raise SystemExit(1)
