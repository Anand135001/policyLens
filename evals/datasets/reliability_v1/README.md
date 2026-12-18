# World Bank Procurement Regulations benchmark seed

This dataset replaces the previous PM-KISAN development dataset in
`evals/datasets/reliability_v1/`.

It is based on the user-provided `/api/v1/documents/search` results for:
- September 2023 - Fifth Edition
- September 2025 - Seventh Edition

The `database_title` and `database_version_label` fields are intentionally
matched to the document title and version labels currently stored in the
PolicyLens database.

## Coverage and limitations

- The initial benchmark covers the approved selection methods for Goods,
  Works, and Non-Consulting Services.
- The evidence quotes are taken from the retrieved chunks shown in the
  submitted search output (2023 p.49; 2025 p.57).
- The dataset includes an unanswerable salary question as an initial
  abstention test.
- This is a small seed benchmark, not a comprehensive evaluation of the
  full procurement regulations.
- The selected editions are the Fifth (September 2023) and Seventh
  (September 2025). The World Bank's publication history also identifies
  a Sixth Edition (February 2025), which is not currently uploaded in the
  PolicyLens workspace. Therefore this seed dataset does not evaluate
  dates between the 2023 and 2025 selected editions as a complete version
  history.
- The revision date 2025-08-29 uses the official World Bank document date
  metadata for the Seventh Edition. The Fifth Edition record uses the
  World Bank publication catalog date 2023-09-30.

## Run

From repository root:

```powershell
uv run python evals/validate_dataset.py
uv run python evals/run_benchmark.py --retrieval-only --temporal-filter --retriever vector
```

Use the output path printed by the run when scoring:

```powershell
uv run python evals/score_benchmark.py --input evals/runs/<generated_run_file>.jsonl --top-k 5
```

For a generation-enabled run, omit `--retrieval-only`. This requires a working
generation provider.
