"""Independent toy corpus and benchmark annotations for the adapter demo.

The corpus is deliberately separate from PolicyLens's PM-KISAN benchmark data.
It must not be used to report PolicyLens's real benchmark quality.
"""

from datetime import date

from examples.external_rag.service import ExternalChunk


CORPUS = [
    ExternalChunk(
        chunk_id="handbook-2024-annual-leave",
        text=(
            "Full-time employees receive 20 days of paid annual leave each "
            "calendar year."
        ),
        document_key="sample_employee_handbook",
        document_title="Sample Employee Handbook",
        version_key="employee_handbook_2024_01_01",
        version_label="2024 edition",
        revision_date=date(2024, 1, 1),
        page_number=4,
        section="Annual Leave",
    ),
    ExternalChunk(
        chunk_id="handbook-2024-leave-carryover",
        text=(
            "Employees may carry over up to five unused annual leave days. "
            "Carried-over days must be used by March 31 of the following year."
        ),
        document_key="sample_employee_handbook",
        document_title="Sample Employee Handbook",
        version_key="employee_handbook_2024_01_01",
        version_label="2024 edition",
        revision_date=date(2024, 1, 1),
        page_number=5,
        section="Annual Leave Carryover",
    ),
    ExternalChunk(
        chunk_id="handbook-2025-annual-leave",
        text=(
            "Full-time employees receive 22 days of paid annual leave each "
            "calendar year."
        ),
        document_key="sample_employee_handbook",
        document_title="Sample Employee Handbook",
        version_key="employee_handbook_2025_01_01",
        version_label="2025 edition",
        revision_date=date(2025, 1, 1),
        page_number=4,
        section="Annual Leave",
    ),
]

CASES = [
    {
        "case_id": "external_annual_leave_2024",
        "question": "How many days of paid annual leave do full-time employees receive?",
        "as_of_date": "2024-06-01",
        "answerable": True,
        "gold_evidence_ids": ["ev_handbook_2024_annual_leave"],
        "stale_evidence_ids": [],
    },
    {
        "case_id": "external_leave_carryover_2024",
        "question": "How many unused annual leave days may employees carry over?",
        "as_of_date": "2024-06-01",
        "answerable": True,
        "gold_evidence_ids": ["ev_handbook_2024_leave_carryover"],
        "stale_evidence_ids": [],
    },
    {
        "case_id": "external_annual_leave_2025",
        "question": "How many days of paid annual leave do full-time employees receive?",
        "as_of_date": "2025-06-01",
        "answerable": True,
        "gold_evidence_ids": ["ev_handbook_2025_annual_leave"],
        "stale_evidence_ids": [],
    },
    {
        "case_id": "external_unanswerable_mobile_reimbursement",
        "question": "What is the monthly mobile phone reimbursement?",
        "as_of_date": "2025-06-01",
        "answerable": False,
        "gold_evidence_ids": [],
        "stale_evidence_ids": [],
    },
]

EVIDENCE = [
    {
        "evidence_id": "ev_handbook_2024_annual_leave",
        "version_key": "employee_handbook_2024_01_01",
        "quote": "Full-time employees receive 20 days of paid annual leave each calendar year.",
        "section": "Annual Leave",
        "page_number": 4,
    },
    {
        "evidence_id": "ev_handbook_2024_leave_carryover",
        "version_key": "employee_handbook_2024_01_01",
        "quote": "Employees may carry over up to five unused annual leave days.",
        "section": "Annual Leave Carryover",
        "page_number": 5,
    },
    {
        "evidence_id": "ev_handbook_2025_annual_leave",
        "version_key": "employee_handbook_2025_01_01",
        "quote": "Full-time employees receive 22 days of paid annual leave each calendar year.",
        "section": "Annual Leave",
        "page_number": 4,
    },
]
