from evals.score_benchmark import score_case


def make_result(
    *,
    answerable=True,
    answer="The expected answer [S1].",
    expected_answer="The expected answer",
    chunks=None,
    generation_status="generated",
    finish_reason="STOP",
):
    return {
        "case": {
            "case_id": "test_case",
            "as_of_date": "2019-06-21",
            "answerable": answerable,
            "expected_answer": expected_answer,
            "gold_evidence_ids": ["gold-1"] if answerable else [],
            "stale_evidence_ids": [],
        },
        "retrieval": {
            "retrieved_chunks": chunks or [],
        },
        "generation": {
            "status": generation_status,
            "answer": answer,
            "finish_reason": finish_reason,
        },
        "system": {
            "retrieval_only": False,
        },
        "timing_ms": {
            "retrieval": 10.0,
            "generation": 20.0,
            "total": 30.0,
        },
    }


def test_valid_gold_citation_is_credited():
    result = make_result(
        answer=(
            "The expected answer [S1]. "
            "Additional unsupported citation [S9]."
        ),
        chunks=[
            {
                "rank": 1,
                "matched_evidence_ids": ["gold-1"],
                "revision_date": "2019-06-21",
            }
        ],
    )

    scored = score_case(result, top_k=5)

    assert scored["gold_evidence_citation_covered"] is True
    assert scored["citation_count"] == 2
    assert scored["invalid_citations"] == ["S9"]
    assert scored["expected_answer_match"] is True
    assert scored["end_to_end_answer_success"] is True


def test_unanswerable_case_has_no_gold_citation_coverage():
    result = make_result(
        answerable=False,
        answer="I cannot answer this from the available information.",
        expected_answer=None,
    )

    scored = score_case(result, top_k=5)

    assert scored["gold_evidence_citation_covered"] is None
    assert scored["abstention_correct"] is True
    assert scored["end_to_end_answer_success"] is None


def test_expected_answer_match_handles_number_grouping():
    test_cases = [
        ("Rs.6000 per year", "Rs. 6,000 per year"),
        ("Rs.150000", "Rs. 1,50,000"),
        ("1234567", "1,234,567"),
    ]

    for expected, generated in test_cases:
        result = make_result(
            answer=generated,
            expected_answer=expected,
        )

        scored = score_case(result, top_k=5)

        assert scored["expected_answer_match"] is True


def test_generation_failure_is_not_counted_as_answer_mismatch():
    result = make_result(
        answer="",
        generation_status="generation_failed",
    )

    scored = score_case(result, top_k=5)

    assert scored["expected_answer_match"] is None
    assert scored["end_to_end_answer_success"] is False
    assert scored["generation_succeeded"] is False


def test_normal_stop_marks_generation_complete():
    result = make_result(finish_reason="STOP")

    scored = score_case(result, top_k=5)

    assert scored["generation_succeeded"] is True
    assert scored["generation_complete"] is True


def test_max_tokens_marks_generation_incomplete():
    result = make_result(finish_reason="MAX_TOKENS")

    scored = score_case(result, top_k=5)

    assert scored["generation_succeeded"] is True
    assert scored["generation_complete"] is False


def test_openrouter_length_marks_generation_incomplete():
    result = make_result(finish_reason="length")

    scored = score_case(result, top_k=5)

    assert scored["generation_succeeded"] is True
    assert scored["generation_complete"] is False


def test_failed_generation_has_no_completeness_result():
    result = make_result(
        answer="",
        generation_status="generation_failed",
    )

    scored = score_case(result, top_k=5)

    assert scored["generation_succeeded"] is False
    assert scored["generation_complete"] is None


def test_expected_fact_evaluator_measures_partial_coverage():
    result = make_result(
        answer="The farmer's bank account number is recorded."
    )

    result["case"]["expected_facts"] = [
        {
            "fact_id": "bank_account",
            "description": "Bank Account Number",
            "match_any": ["bank account number"],
        },
        {
            "fact_id": "aadhaar",
            "description": "Aadhaar Number",
            "match_any": ["aadhaar number"],
        },
    ]

    scored = score_case(result, top_k=5)

    assert scored["expected_fact_count"] == 2
    assert scored["matched_expected_fact_count"] == 1
    assert scored["expected_fact_coverage"] == 0.5

    assert scored["matched_expected_fact_ids"] == [
        "bank_account"
    ]

    assert scored["missing_expected_fact_ids"] == [
        "aadhaar"
    ]


def test_expected_fact_matching_respects_word_boundaries():
    from evals.score_benchmark import evaluate_expected_facts

    facts = [
        {
            "fact_id": "name",
            "description": "Name",
            "match_any": ["name"],
        }
    ]

    result = evaluate_expected_facts(
        "The surname is recorded.",
        facts,
    )

    assert result["matched_expected_fact_count"] == 0
    assert result["expected_fact_coverage"] == 0.0


def test_generation_failure_is_excluded_from_fact_coverage():
    result = make_result(
        answer="",
        generation_status="generation_failed",
    )

    result["case"]["expected_facts"] = [
        {
            "fact_id": "bank_account",
            "description": "Bank Account Number",
            "match_any": ["bank account number"],
        }
    ]

    scored = score_case(result, top_k=5)

    assert scored["expected_fact_count"] == 1
    assert scored["matched_expected_fact_count"] is None
    assert scored["expected_fact_coverage"] is None


def test_structured_citation_is_credited_using_context_id():
    result = make_result(
        answer="The expected answer.",
        chunks=[
            {
                "rank": 1,
                "chunk_id": "chunk-1",
                "matched_evidence_ids": ["gold-1"],
                "revision_date": "2019-06-21",
            }
        ],
    )

    result["generation"]["citations"] = [
        {
            "citation_id": "citation-1",
            "context_id": "chunk-1",
            "quote": "The expected answer",
            "metadata": {},
        }
    ]

    scored = score_case(result, top_k=5)

    assert scored["gold_evidence_citation_covered"] is True
    assert scored["citation_count"] == 1
    assert scored["invalid_citations"] == []


def test_structured_citation_with_unknown_context_is_invalid():
    result = make_result(
        answer="The expected answer.",
        chunks=[
            {
                "rank": 1,
                "chunk_id": "chunk-1",
                "matched_evidence_ids": ["gold-1"],
                "revision_date": "2019-06-21",
            }
        ],
    )

    result["generation"]["citations"] = [
        {
            "citation_id": "citation-unknown",
            "context_id": "unknown-chunk",
            "quote": "Some unsupported quote",
            "metadata": {},
        }
    ]

    scored = score_case(result, top_k=5)

    assert scored["gold_evidence_citation_covered"] is False
    assert scored["citation_count"] == 1
    assert scored["invalid_citations"] == ["citation-unknown"]


def test_stale_version_diagnostic_explains_expected_and_retrieved_versions():
    result = make_result(
        answer="Employees receive 20 days of paid annual leave.",
        expected_answer="22 days",
        chunks=[
            {
                "rank": 1,
                "chunk_id": "leave-2024",
                "version_key": "handbook-2024",
                "version_label": "2024 edition",
                "revision_date": "2024-01-01",
                "matched_evidence_ids": ["leave-2024-evidence"],
            }
        ],
    )
    result["case"].update(
        {
            "as_of_date": "2025-06-01",
            "expected_version_keys": ["handbook-2025"],
            "gold_evidence_ids": ["leave-2025-evidence"],
            "stale_evidence_ids": ["leave-2024-evidence"],
        }
    )

    scored = score_case(result, top_k=3)

    assert scored["case_status"] == "failed"
    assert scored["version_comparison"]["expected_version_keys"] == [
        "handbook-2025"
    ]
    assert scored["version_comparison"]["retrieved_version_keys"] == [
        "handbook-2024"
    ]
    assert scored["evidence_comparison"]["missing_gold_evidence_ids"] == [
        "leave-2025-evidence"
    ]
    diagnostics = {item["code"]: item for item in scored["diagnostics"]}
    assert "STALE_EVIDENCE" in diagnostics
    assert "VERSION_MISMATCH" in diagnostics
    assert "MISSING_GOLD_EVIDENCE" in diagnostics
    assert "handbook-2024" in diagnostics["VERSION_MISMATCH"]["message"]


def test_answer_mismatch_diagnostic_includes_expected_and_generated_answers():
    result = make_result(
        answer="The policy allows 20 days.",
        expected_answer="22 days",
        chunks=[
            {
                "rank": 1,
                "chunk_id": "leave-2025",
                "matched_evidence_ids": ["gold-1"],
            }
        ],
    )

    scored = score_case(result, top_k=3)

    diagnostics = {item["code"]: item for item in scored["diagnostics"]}
    assert scored["case_status"] == "failed"
    assert diagnostics["ANSWER_MISMATCH"]["details"] == {
        "expected_answer": "22 days",
        "actual_answer": "The policy allows 20 days.",
    }


def test_missing_expected_facts_are_explained_in_case_diagnostics():
    result = make_result(answer="The farmer's bank account number is recorded.")
    result["case"]["expected_facts"] = [
        {
            "fact_id": "bank_account",
            "description": "Bank Account Number",
            "match_any": ["bank account number"],
        },
        {
            "fact_id": "aadhaar",
            "description": "Aadhaar Number",
            "match_any": ["aadhaar number"],
        },
    ]
    result["retrieval"]["retrieved_chunks"] = [
        {"rank": 1, "matched_evidence_ids": ["gold-1"]}
    ]

    scored = score_case(result, top_k=3)

    diagnostics = {item["code"]: item for item in scored["diagnostics"]}
    assert scored["case_status"] == "failed"
    assert diagnostics["MISSING_EXPECTED_FACTS"]["details"]["missing_fact_ids"] == [
        "aadhaar"
    ]


def test_correct_unanswerable_case_is_reported_as_passed():
    result = make_result(
        answerable=False,
        answer="I couldn't find sufficient evidence to answer.",
        expected_answer=None,
    )

    scored = score_case(result, top_k=3)

    assert scored["case_status"] == "passed"
    assert scored["diagnostics"] == []


def test_retrieval_only_case_does_not_report_generation_or_citation_failures():
    result = make_result(
        answer="",
        generation_status="skipped_retrieval_only",
        chunks=[
            {
                "rank": 1,
                "chunk_id": "chunk-1",
                "matched_evidence_ids": ["gold-1"],
                "revision_date": "2019-06-21",
            }
        ],
    )
    result["system"]["retrieval_only"] = True

    scored = score_case(result, top_k=3)

    assert scored["case_status"] == "passed"
    assert scored["diagnostics"] == []
    assert scored["answer_comparison"] is None


def test_future_revision_diagnostic_includes_case_date_and_chunk():
    result = make_result(
        chunks=[
            {
                "rank": 1,
                "chunk_id": "future-chunk",
                "version_key": "handbook-2020",
                "revision_date": "2020-01-01",
                "matched_evidence_ids": ["gold-1"],
            }
        ],
    )
    result["case"]["as_of_date"] = "2019-06-21"

    scored = score_case(result, top_k=3)

    diagnostics = {item["code"]: item for item in scored["diagnostics"]}
    assert scored["case_status"] == "failed"
    assert diagnostics["FUTURE_REVISION"]["details"]["as_of_date"] == "2019-06-21"
    assert diagnostics["FUTURE_REVISION"]["details"]["chunk_ranks"] == [1]



def test_missing_expected_answer_is_not_scored_as_an_answer_mismatch():
    result = make_result(
        answer="A generated answer without a configured gold answer.",
        expected_answer=None,
    )
    result["case"]["gold_evidence_ids"] = []

    scored = score_case(result, top_k=3)

    assert scored["expected_answer_match"] is None
    assert scored["end_to_end_answer_success"] is None
    assert scored["answer_comparison"] is None
    assert scored["gold_evidence_citation_covered"] is None
    assert scored["case_status"] == "not_evaluated"
    assert "ANSWER_MISMATCH" not in {
        item["code"] for item in scored["diagnostics"]
    }
