from evals.score_benchmark import score_case


def make_result(
    *,
    answerable=True,
    answer="The expected answer [S1].",
    expected_answer="The expected answer",
    chunks=None,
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
            "status": "generated",
            "answer": answer,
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


def test_unanswerable_case_has_no_gold_citation_coverage():
    result = make_result(
        answerable=False,
        answer="I cannot answer this from the available information.",
        expected_answer=None,
    )

    scored = score_case(result, top_k=5)

    assert scored["gold_evidence_citation_covered"] is None
    assert scored["abstention_correct"] is True
