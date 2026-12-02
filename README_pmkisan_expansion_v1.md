# PolicyLens — PM-KISAN benchmark expansion v1

## What this patch adds

- 30 evidence annotations: 15 fact passages for the 21 June 2019 revision and 15 for the 29 March 2020 revision.
- 32 benchmark cases: 14 answerable question types per revision plus two unanswerable/out-of-scope questions per revision.
- Existing evidence and cases are retained. The patch is idempotent and makes backups before editing.
- `documents.jsonl` and `versions.jsonl` are not modified. The patch uses the two PM-KISAN versions already present in the project's local database and dataset registry.

After applying, expected totals are **34 evidence records** and **34 cases** (including the four existing evidence records and two existing Aadhaar historical cases).

## Apply from the PolicyLens repository root

Copy `apply_pmkisan_expansion_v1.py` into the repository root, then run:

```powershell
uv run python apply_pmkisan_expansion_v1.py
uv run python evals/validate_dataset.py
```

Expected validator counts:

```text
Documents: 1
Versions:  2
Evidence:  34
Cases:     34
Status: PASSED
```

The patch writes backups:

- `evidence.before_pmkisan_expansion_v1.bak`
- `cases.before_pmkisan_expansion_v1.bak`

## Important evaluator adjustment before scoring

The new dataset includes unanswerable cases. In `evals/score_benchmark.py`, unanswerable cases must not be counted as zero-relevance answerable retrieval cases when averaging Recall@K, Precision@K and MRR. Set those three per-case metrics to `None` when `case.get("answerable", True)` is false; the existing `rate()` helper already excludes `None`.

Generation/abstention should be measured separately for these cases. In retrieval-only mode, expected-answer accuracy and citation coverage remain `N/A`.

## Page-number verification

The `page_number` values are based on the printed pagination in the source PDFs and the page metadata previously observed in the PolicyLens runs. They are provisional until each quote is confirmed against `DocumentChunk.page_numbers` in the user's local parsed database. After the first retrieval-only run, inspect `matched_evidence_ids`; any quote not matched should be checked for page number and extracted-text normalization before changing the quote itself.

## Source documents

1. PM-KISAN Operational Guidelines, revised 21 June 2019: https://www.pmkisan.gov.in/Documents/Revised%20Operational%20Guidelines%20-%20PM-Kisan%20Scheme.pdf
2. PM-KISAN Operational Guidelines, revised 29 March 2020: https://pmkisan.gov.in/Documents/RevisedPM-KISANOperationalGuidelines%28English%29.pdf

The 2019 document identifies the June 2019 revision date and supplies the 2019 scheme rules; the 2020 official PDF identifies the March 2020 revision date and contains the corresponding updated provisions.
