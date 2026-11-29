"""Add product-scoped clause version records, active versions, and release history."""

import sqlalchemy as sa
from alembic import op


revision = "20261123_clause_versions"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "clause_versions",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("product_id", sa.BigInteger(), sa.ForeignKey("products.id"), nullable=False),
        sa.Column("status", sa.String(16), server_default="building", nullable=False),
        sa.Column("pdf_object_key", sa.Text(), nullable=False),
        sa.Column("pdf_sha256", sa.String(64), nullable=False),
        sa.Column("markdown_object_key", sa.Text(), nullable=True),
        sa.Column("markdown_sha256", sa.String(64), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.UniqueConstraint("product_id", "id", name="uq_clause_versions_product_id"),
        sa.CheckConstraint("status IN ('building', 'ready', 'failed')", name="ck_clause_versions_status"),
        sa.CheckConstraint(
            "btrim(pdf_object_key) <> '' AND pdf_sha256 ~ '^[0-9a-f]{64}$'",
            name="ck_clause_versions_pdf_artifact",
        ),
        sa.CheckConstraint(
            "(markdown_object_key IS NULL) = (markdown_sha256 IS NULL) "
            "AND (markdown_object_key IS NULL OR "
            "(btrim(markdown_object_key) <> '' AND markdown_sha256 ~ '^[0-9a-f]{64}$')) "
            "AND (status <> 'ready' OR markdown_object_key IS NOT NULL)",
            name="ck_clause_versions_markdown_artifact",
        ),
    )
    op.create_table(
        "clause_active_versions",
        sa.Column("product_id", sa.BigInteger(), sa.ForeignKey("products.id"), primary_key=True),
        sa.Column("version_id", sa.Uuid(), nullable=True),
        sa.Column("release_revision", sa.BigInteger(), server_default="0", nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.ForeignKeyConstraint(
            ["product_id", "version_id"], ["clause_versions.product_id", "clause_versions.id"],
            name="fk_clause_active_versions_version",
        ),
        sa.CheckConstraint(
            "release_revision >= 0 AND (version_id IS NULL OR release_revision > 0)",
            name="ck_clause_active_versions_revision",
        ),
    )
    op.create_table(
        "clause_release_events",
        sa.Column("product_id", sa.BigInteger(), sa.ForeignKey("products.id"), primary_key=True),
        sa.Column("release_revision", sa.BigInteger(), primary_key=True),
        sa.Column("from_version_id", sa.Uuid(), nullable=True),
        sa.Column("to_version_id", sa.Uuid(), nullable=True),
        sa.Column("action", sa.String(16), nullable=False),
        sa.Column("operator", sa.Text(), nullable=False),
        sa.Column("reason", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.ForeignKeyConstraint(
            ["product_id", "from_version_id"], ["clause_versions.product_id", "clause_versions.id"],
            name="fk_clause_release_events_from_version",
        ),
        sa.ForeignKeyConstraint(
            ["product_id", "to_version_id"], ["clause_versions.product_id", "clause_versions.id"],
            name="fk_clause_release_events_to_version",
        ),
        sa.CheckConstraint("release_revision > 0", name="ck_clause_release_events_revision"),
        sa.CheckConstraint(
            "from_version_id IS DISTINCT FROM to_version_id AND ("
            "(action = 'publish' AND to_version_id IS NOT NULL) OR "
            "(action = 'rollback' AND from_version_id IS NOT NULL AND to_version_id IS NOT NULL) OR "
            "(action = 'restore_legacy' AND from_version_id IS NOT NULL AND to_version_id IS NULL))",
            name="ck_clause_release_events_transition",
        ),
        sa.CheckConstraint("btrim(operator) <> '' AND btrim(reason) <> ''", name="ck_clause_release_events_details"),
    )
    op.add_column("parent_chunks", sa.Column("version_id", sa.Uuid(), nullable=True))
    op.create_foreign_key(
        "fk_parent_chunks_clause_version", "parent_chunks", "clause_versions",
        ["product_id", "version_id"], ["product_id", "id"],
    )
    op.create_index("idx_parent_chunks_product_version", "parent_chunks", ["product_id", "version_id"])


def downgrade() -> None:
    op.execute("LOCK TABLE parent_chunks, clause_versions, clause_active_versions, clause_release_events "
               "IN ACCESS EXCLUSIVE MODE")
    op.execute("""
        DO $$ BEGIN
            IF EXISTS (SELECT 1 FROM clause_versions)
                OR EXISTS (SELECT 1 FROM clause_active_versions)
                OR EXISTS (SELECT 1 FROM clause_release_events) THEN
                RAISE EXCEPTION 'Cannot downgrade while clause version data exists';
            END IF;
        END $$
    """)
    op.drop_index("idx_parent_chunks_product_version", table_name="parent_chunks")
    op.drop_constraint("fk_parent_chunks_clause_version", "parent_chunks", type_="foreignkey")
    op.drop_column("parent_chunks", "version_id")
    op.drop_table("clause_release_events")
    op.drop_table("clause_active_versions")
    op.drop_table("clause_versions")
