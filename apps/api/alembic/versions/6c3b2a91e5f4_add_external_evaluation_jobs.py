"""add durable external evaluation jobs

Revision ID: 6c3b2a91e5f4
Revises: 30f5836ada14
Create Date: 2026-12-26
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "6c3b2a91e5f4"
down_revision: Union[str, Sequence[str], None] = "30f5836ada14"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "external_evaluation_jobs",
        sa.Column("job_id", sa.String(length=32), nullable=False),
        sa.Column("status", sa.String(length=16), nullable=False),
        sa.Column("project_name", sa.String(length=80), nullable=False),
        sa.Column("endpoint", sa.Text(), nullable=False),
        sa.Column("bearer_token_ciphertext", sa.Text(), nullable=True),
        sa.Column("timeout_seconds", sa.Float(), nullable=False),
        sa.Column("top_k", sa.Integer(), nullable=False),
        sa.Column("mode", sa.String(length=20), nullable=False),
        sa.Column("cases_payload", sa.JSON(), nullable=False),
        sa.Column("evidence_payload", sa.JSON(), nullable=False),
        sa.Column("case_count", sa.Integer(), nullable=False),
        sa.Column("run_id", sa.String(length=80), nullable=True),
        sa.Column("raw_file", sa.String(length=255), nullable=True),
        sa.Column("score_file", sa.String(length=255), nullable=True),
        sa.Column("error", sa.Text(), nullable=True),
        sa.Column("attempt_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("worker_id", sa.String(length=64), nullable=True),
        sa.Column("lease_expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint(
            "status IN ('queued', 'running', 'succeeded', 'failed')",
            name="ck_external_evaluation_jobs_status",
        ),
        sa.PrimaryKeyConstraint("job_id"),
    )
    op.create_index(
        "ix_external_evaluation_jobs_status_created_at",
        "external_evaluation_jobs",
        ["status", "created_at"],
    )
    op.create_index(
        "ix_external_evaluation_jobs_lease_expires_at",
        "external_evaluation_jobs",
        ["lease_expires_at"],
    )


def downgrade() -> None:
    op.drop_index(
        "ix_external_evaluation_jobs_lease_expires_at",
        table_name="external_evaluation_jobs",
    )
    op.drop_index(
        "ix_external_evaluation_jobs_status_created_at",
        table_name="external_evaluation_jobs",
    )
    op.drop_table("external_evaluation_jobs")
