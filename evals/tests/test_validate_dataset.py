import pytest

from evals.validate_dataset import (
    DatasetValidationError,
    validate_expected_facts,
)


def make_case(expected_facts=None, answerable=True):
    case = {"answerable": answerable}

    if expected_facts is not None:
        case["expected_facts"] = expected_facts

    return case


def valid_facts():
    return [
        {
            "fact_id": "beneficiary_name",
            "description": "Name of the beneficiary",
            "match_any": ["name"],
        },
        {
            "fact_id": "bank_account_number",
            "description": "Bank Account Number",
            "match_any": [
                "bank account number",
                "bank account no",
            ],
        },
    ]


def test_expected_facts_are_optional():
    case = make_case()

    validate_expected_facts(case, "Test case")


def test_valid_expected_facts():
    case = make_case(expected_facts=valid_facts())

    validate_expected_facts(case, "Test case")


def test_duplicate_fact_ids_are_rejected():
    facts = valid_facts()
    facts[1]["fact_id"] = "BENEFICIARY_NAME"

    with pytest.raises(
        DatasetValidationError,
        match="Duplicate fact_id",
    ):
        validate_expected_facts(
            make_case(expected_facts=facts),
            "Test case",
        )


def test_empty_match_any_is_rejected():
    facts = valid_facts()
    facts[0]["match_any"] = []

    with pytest.raises(
        DatasetValidationError,
        match="match_any",
    ):
        validate_expected_facts(
            make_case(expected_facts=facts),
            "Test case",
        )


def test_missing_fact_fields_are_rejected():
    facts = [
        {
            "fact_id": "beneficiary_name",
            "description": "Name of the beneficiary",
        }
    ]

    with pytest.raises(
        DatasetValidationError,
        match="Missing fields",
    ):
        validate_expected_facts(
            make_case(expected_facts=facts),
            "Test case",
        )


def test_unanswerable_case_cannot_have_expected_facts():
    case = make_case(
        expected_facts=valid_facts(),
        answerable=False,
    )

    with pytest.raises(
        DatasetValidationError,
        match="Unanswerable cases",
    ):
        validate_expected_facts(case, "Test case")