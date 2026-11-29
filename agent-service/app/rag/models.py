from uuid import UUID

from sqlalchemy import (
    ARRAY,
    BigInteger,
    CheckConstraint,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import UUID as PG_UUID
from sqlalchemy.orm import Mapped, mapped_column

from app.common.models import Base, CreateAtMixin, UpdateAtMixin


class ClauseVersion(Base, CreateAtMixin, UpdateAtMixin):
    __tablename__ = "clause_versions"
    __table_args__ = (
        UniqueConstraint("product_id", "id", name="uq_clause_versions_product_id"),
        CheckConstraint("status IN ('building', 'ready', 'failed')", name="ck_clause_versions_status"),
        CheckConstraint(
            "btrim(pdf_object_key) <> '' AND pdf_sha256 ~ '^[0-9a-f]{64}$'",
            name="ck_clause_versions_pdf_artifact",
        ),
        CheckConstraint(
            "(markdown_object_key IS NULL) = (markdown_sha256 IS NULL) "
            "AND (markdown_object_key IS NULL OR "
            "(btrim(markdown_object_key) <> '' AND markdown_sha256 ~ '^[0-9a-f]{64}$')) "
            "AND (status <> 'ready' OR markdown_object_key IS NOT NULL)",
            name="ck_clause_versions_markdown_artifact",
        ),
    )

    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True)
    product_id: Mapped[int] = mapped_column(BigInteger, ForeignKey("products.id"))
    status: Mapped[str] = mapped_column(String(16), server_default="building")
    pdf_object_key: Mapped[str] = mapped_column(Text)
    pdf_sha256: Mapped[str] = mapped_column(String(64))
    markdown_object_key: Mapped[str | None] = mapped_column(Text)
    markdown_sha256: Mapped[str | None] = mapped_column(String(64))


class ClauseActiveVersion(Base, UpdateAtMixin):
    __tablename__ = "clause_active_versions"
    __table_args__ = (
        ForeignKeyConstraint(
            ["product_id", "version_id"], ["clause_versions.product_id", "clause_versions.id"],
            name="fk_clause_active_versions_version",
        ),
        CheckConstraint(
            "release_revision >= 0 AND (version_id IS NULL OR release_revision > 0)",
            name="ck_clause_active_versions_revision",
        ),
    )

    product_id: Mapped[int] = mapped_column(BigInteger, ForeignKey("products.id"), primary_key=True)
    version_id: Mapped[UUID | None] = mapped_column(PG_UUID(as_uuid=True))
    release_revision: Mapped[int] = mapped_column(BigInteger, server_default="0")


class ClauseReleaseEvent(Base, CreateAtMixin):
    __tablename__ = "clause_release_events"
    __table_args__ = (
        ForeignKeyConstraint(
            ["product_id", "from_version_id"], ["clause_versions.product_id", "clause_versions.id"],
            name="fk_clause_release_events_from_version",
        ),
        ForeignKeyConstraint(
            ["product_id", "to_version_id"], ["clause_versions.product_id", "clause_versions.id"],
            name="fk_clause_release_events_to_version",
        ),
        CheckConstraint("release_revision > 0", name="ck_clause_release_events_revision"),
        CheckConstraint(
            "from_version_id IS DISTINCT FROM to_version_id AND ("
            "(action = 'publish' AND to_version_id IS NOT NULL) OR "
            "(action = 'rollback' AND from_version_id IS NOT NULL AND to_version_id IS NOT NULL) OR "
            "(action = 'restore_legacy' AND from_version_id IS NOT NULL AND to_version_id IS NULL))",
            name="ck_clause_release_events_transition",
        ),
        CheckConstraint("btrim(operator) <> '' AND btrim(reason) <> ''", name="ck_clause_release_events_details"),
    )

    product_id: Mapped[int] = mapped_column(BigInteger, ForeignKey("products.id"), primary_key=True)
    release_revision: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    from_version_id: Mapped[UUID | None] = mapped_column(PG_UUID(as_uuid=True))
    to_version_id: Mapped[UUID | None] = mapped_column(PG_UUID(as_uuid=True))
    action: Mapped[str] = mapped_column(String(16))
    operator: Mapped[str] = mapped_column(Text)
    reason: Mapped[str] = mapped_column(Text)


class ParentChunk(Base, CreateAtMixin):
    """父知识块"""

    __tablename__ = "parent_chunks"
    __table_args__ = (
        ForeignKeyConstraint(
            ["product_id", "version_id"], ["clause_versions.product_id", "clause_versions.id"],
            name="fk_parent_chunks_clause_version",
        ),
        Index("idx_parent_chunks_product_version", "product_id", "version_id"),
    )

    id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        primary_key=True,
    )
    product_id: Mapped[int] = mapped_column(BigInteger)
    version_id: Mapped[UUID | None] = mapped_column(PG_UUID(as_uuid=True))
    clause_name: Mapped[str] = mapped_column(String(300))
    section_path: Mapped[list[str]] = mapped_column(
        ARRAY(Text),
        default=list,
    )
    content: Mapped[str] = mapped_column(Text)
