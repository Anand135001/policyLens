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